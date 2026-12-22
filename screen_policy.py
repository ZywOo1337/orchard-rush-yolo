"""Conservative motion tracking and swipe selection for Plix screen pixels."""

from dataclasses import dataclass, field
from itertools import count
import math

import cv2
import numpy as np

from fruit_review import recovered_fragment


# 时间阈值按每秒 60 个刻度计算，和实际截图帧率无关。
FRUIT_CONFIDENCE = 0.20
BOMB_CONFIDENCE = 0.15
WEAK_FRUIT_CONFIDENCE = 0.11
POMEGRANATE_CONFIDENCE = 0.24
# 低于这两个值时，先连续观察，再决定是否出刀。
POMEGRANATE_FAST_CONFIDENCE = 0.50
FRUIT_FAST_CONFIDENCE = 0.35
TRACK_TTL = 11
FRUIT_RECOVERY_TICKS = 7
ROTATING_FRUIT_RECOVERY_TICKS = 10
ROTATING_FRUITS = frozenset(('banana', 'orange', 'lemon'))
CITRUS_LABELS = frozenset(('orange', 'lemon'))
BOMB_TTL = 18
FRUIT_COOLDOWN = 2
POMEGRANATE_COOLDOWN = 1
REPEATED_RETRY_LABELS = frozenset(('banana', 'lemon'))
REPEATED_RETRY_COOLDOWN = 5
BASE_GRAVITY = 0.32
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


@dataclass
class Track:
    label: str
    rect: tuple
    center: tuple
    first: tuple
    tick: int
    confidence: float
    vx: float = 0
    vy: float = 0
    observations: int = 1
    coherent_updates: int = 0
    max_displacement: float = 0
    movement_tick: int = -1000
    appearance: np.ndarray | None = None
    bomb_entangled: bool = False
    # 保存上次拖动时的目标状态，用于判断后续观测是否值得补切。
    swipe_tick: int | None = None
    swipe_center: tuple | None = None
    swipe_size: tuple | None = None
    swipe_label: str | None = None
    swipe_velocity: tuple | None = None
    swipe_observation: int = 0
    swipes: int = 0
    missed_after_swipe: bool = False
    guard_deferred_until: int = -1
    # 被最终复查拦下也需要换一条路线，但不能计入已执行的拖动。
    blocked_paths: int = 0
    yolo_confirmed: bool = False
    # 只累计时间相近的观测。同一帧的重复框、长时间失踪后的重现都不能凑够三次。
    consecutive: int = 1
    previous_confidence: float = 0.0
    previous_size: tuple | None = None
    # 最多保留 9 个刻度，供慢果或夹杂重复画面的轨迹确认运动。炸弹单独测速。
    motion_history: tuple = ()
    # 日志按轨迹编号区分同屏的多颗水果，暂停再开始也不复用旧编号。
    track_id: int = field(default_factory=count(1).__next__, init=False, compare=False)
    wait_reason: str = field(default='', init=False, compare=False)

    @property
    def size(self):
        return self.rect[2] - self.rect[0], self.rect[3] - self.rect[1]

    @property
    def recent_centers(self):
        # 瞄准只使用最近 5 个刻度，防止较早的速度拉偏落点。
        return tuple(p for p in self.motion_history if self.tick - p[0] <= 5)

    # 【汇报 05】上一中心和新中心相减，再除以经过的时间刻度。坐标向下为正，上升时 vy 为负。
    # 例如 2 个刻度从 y=400 到 380，本次纵向速度为 −10 像素/刻度，后续会与历史速度融合。
    def update(self, label, rect, confidence, tick):
        # 用两次观测的中心变化除以时间差，得到每个时间刻度的位移。
        x, y = center_of(rect)
        if tick > self.tick:
            elapsed = tick - self.tick
            if label not in ('bomb', 'pomegranate') and label == self.label and elapsed <= 2:
                recent = self.motion_history + ((self.tick, *self.center),)
                self.motion_history = tuple(p for p in recent if tick - p[0] <= 9)
            else:
                self.motion_history = ()
            self.previous_confidence = self.confidence if self.label == label and elapsed <= 7 else 0.0
            self.previous_size = self.size if self.label == label and elapsed <= 3 else None
            self.consecutive = self.consecutive + 1 if elapsed <= 7 else 1
            vx = (x - self.center[0]) / elapsed
            vy = (y - self.center[1]) / elapsed
            # 快果看单帧，慢果在下面累计几帧。屏幕刷新越快，单帧位移越小。
            if math.dist((x, y), self.center) >= 3.2:
                self.movement_tick = tick
            # 对低分框检查连续两段位移，避免将先上跳、再下跳的检测框当作飞行轨迹。
            if elapsed <= 7 and (label == self.label or label in CITRUS_LABELS and self.label in CITRUS_LABELS):
                speed = math.hypot(vx, vy)
                expected_error = elapsed * math.hypot(vx - self.vx, vy - self.vy)
                consistent = self.consecutive <= 2 or (
                    vx * self.vx + vy * self.vy >= 0
                    and expected_error <= max(8, .23 * min(self.size)) + elapsed)
                self.coherent_updates = self.coherent_updates + 1 if .9 <= speed <= 19 and consistent else 0
                # 录屏和浏览器可能重复显示同一张图。两次真实移动之间夹着重复帧，
                # 或者每次只走两三个像素，都可以用短轨迹确认，无须降低单帧门槛。
                if (self.motion_history and .5 <= speed <= 19
                        and (self.coherent_updates < 2 or tick - self.movement_tick > 7)):
                    point = (tick, x, y)
                    short = tuple(p for p in self.motion_history if tick - p[0] <= 5)
                    # 低分框通过运动确认后，仍要用前后截图的纹理和像素变化复核。
                    if (sustained_travel(short, point, self.size)
                            or (not self.swipes and len(short) < len(self.motion_history)
                                and sustained_travel(self.motion_history, point, self.size))):
                        self.movement_tick = tick
                        self.coherent_updates = max(2, self.coherent_updates)
            else:
                self.coherent_updates = 0
            weight = 0.60 if self.observations > 1 else 1.0
            self.vx = self.vx * (1 - weight) + vx * weight
            self.vy = self.vy * (1 - weight) + vy * weight
            self.observations += 1
        # 记录离首次中心的最远距离，避免来回抖动不断累加。
        self.max_displacement = max(self.max_displacement, math.dist((x, y), self.first))
        self.center = (x, y)
        self.confidence = confidence
        self.rect = rect
        self.label = label
        self.tick = tick


def center_of(rect):
    x1, y1, x2, y2 = rect
    return (x1 + x2) / 2, (y1 + y2) / 2


def sustained_travel(history, point, size):
    """短时间内至少走两步，总位移足够且方向一致，排除静止、来回晃动和突然跳框。"""
    if len(history) < 2:
        return False
    net = math.dist(history[0][1:], point[1:])
    if net < max(6., .09 * min(size)):
        return False
    distance = 0.
    moves = 0
    for (t0, x0, y0), (t1, x1, y1) in zip(history, history[1:] + (point,)):
        step = math.hypot(x1 - x0, y1 - y0)
        if t1 <= t0 or step > 19 * (t1 - t0):
            return False
        distance += step
        moves += step >= .9
    return moves >= 2 and net >= .90 * distance


def rotating_travel(track, motion, shape):
    """香蕉、柠檬旋转时框的高度会跳动。另查是否沿同一方向走了至少三步。"""
    if (track.label not in ROTATING_FRUITS or track.confidence < FRUIT_CONFIDENCE
            or len(track.recent_centers) < 3 or motion is None):
        return False
    points = track.recent_centers + ((track.tick, *track.center),)
    _, x0, y0 = points[0]
    dx, dy = track.center[0] - x0, track.center[1] - y0
    length = math.hypot(dx, dy)
    if length < max(12, .2 * min(track.size)):
        return False
    steps = 0
    last = 0.
    for _, x, y in points[1:]:
        forward = ((x - x0) * dx + (y - y0) * dy) / length
        lateral = abs((x - x0) * dy - (y - y0) * dx) / length
        if lateral > 6 or forward < last - 1 or forward - last > 19:
            return False
        steps += forward - last >= 2
        last = forward
    # 纯色果皮旋转时中心像素变化可能很少。已沿同一方向走了三步后，
    # 也允许用包含果皮边缘的完整框复核，此时要求至少 36% 的像素发生变化。
    return steps >= 3 and (motion_at(motion, track.rect, shape)
                           or motion_at(motion, track.rect, shape, full_box=True))


def gravity_for(shape):
    if shape is None:
        return BASE_GRAVITY
    return BASE_GRAVITY * (shape[0] / 520.0)


def smooth_aim(track, gravity):
    """用最近几帧的中心拟合短轨迹，减少一帧内检测框抖动造成的速度误差。"""
    history = track.recent_centers
    if len(history) < 3:
        return None
    # 以检测时刻为零点，先扣掉下落位移，横纵两个方向就都能按匀速直线拟合。
    samples = [(0, *track.center)]
    for tick, x, y in history:
        t = tick - track.tick
        samples.append((t, x, y - .5 * gravity * t * t))
    n = len(samples)
    mean_t = sum(t for t, _, _ in samples) / n
    spread = sum((t - mean_t) ** 2 for t, _, _ in samples)
    vx = sum((t - mean_t) * x for t, x, _ in samples) / spread
    vy = sum((t - mean_t) * y for t, _, y in samples) / spread
    x = sum(x for _, x, _ in samples) / n - mean_t * vx
    y = sum(y for _, _, y in samples) / n - mean_t * vy
    # 两颗水果交错或遮挡后，旧轨迹可能已经失效。偏差过大就放弃拟合。
    if math.dist((x, y), track.center) > .22 * min(track.size):
        return None
    return ((x + track.center[0]) / 2, (y + track.center[1]) / 2, vx, vy)


# 【汇报 06】只修正本刀瞄准使用的速度，避免改变下一帧的身份匹配。输出中心 x、y 及速度 vx、vy。
def aiming_motion(track, shape, *, smooth=False):
    """重复画面或检测框突然反向时，用短轨迹估速。保留轨迹原始测速供下一帧关联。"""
    raw = (*track.center, track.vx, track.vy)
    history = track.recent_centers
    if history and track.previous_size and track.vy < -1:
        # 上一帧下半颗在屏幕外，检测框中心只走了正常距离的一部分。
        # 首次露全时用可见上边缘估速，和原速度取平均，限制突然跳框的影响。
        old_w, old_h = track.previous_size
        last_tick, _, last_y = history[-1]
        bottom = shape[0] - 2
        w, h = track.size
        if (track.rect[3] < bottom <= last_y + old_h / 2 and h >= 1.15 * old_h
                and .8 * old_w <= w <= 1.25 * old_w):
            top_speed = (track.rect[1] - (last_y - old_h / 2)) / (track.tick - last_tick)
            if -26 <= top_speed < track.vy:
                return (*track.center, track.vx, (top_speed + track.vy) / 2)
    if len(history) < 3:
        return raw
    dx, dy = (now - prev for now, prev in zip(track.center, history[-1][1:]))
    sx, sy = (now - first for now, first in zip(track.center, history[0][1:]))
    # 只有过去已经走出明显距离，最后一步却停住或逆向跳动，才单独处理。
    irregular = (math.hypot(sx, sy) >= max(14., .15 * min(track.size))
                 and (math.hypot(dx, dy) < 1 or dx * sx + dy * sy < 0))
    if not (irregular or smooth):
        return raw
    fit = smooth_aim(track, gravity_for(shape))
    if fit is None:
        return raw
    x, y, vx, vy = fit
    if irregular and math.hypot(vx, vy) <= 21:
        return x, y, vx, vy
    if smooth:
        return x, y, (vx + track.vx) / 2, (vy + track.vy) / 2
    return raw


def predict_rect(rect, vx, vy, dt, gravity=0.0):
    dx = vx * dt
    dy = vy * dt + 0.5 * gravity * dt * dt
    x1, y1, x2, y2 = rect
    return x1 + dx, y1 + dy, x2 + dx, y2 + dy


def rect_gap(a, b):
    """Return Euclidean edge-to-edge clearance between two (x1, y1, x2, y2) boxes (0 if overlapping)."""
    dx = max(a[0] - b[2], 0.0, b[0] - a[2])
    dy = max(a[1] - b[3], 0.0, b[1] - a[3])
    return math.hypot(dx, dy)


def _bomb_pair_side(point, centers, margin):
    (ax, ay), (bx, by) = centers
    dx, dy = bx - ax, by - ay
    span = math.hypot(dx, dy)
    if span < 2 * margin:
        return 0
    projection = ((point[0] - ax) * dx + (point[1] - ay) * dy) / span
    if projection < -margin:
        return -1
    return 1 if projection > span + margin else 0


def _point_segment_dist(px, py, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-9:
        return math.hypot(px - a[0], py - a[1])
    t = max(0.0, min(1.0, ((px - a[0]) * dx + (py - a[1]) * dy) / length_sq))
    return math.hypot(a[0] + t * dx - px, a[1] + t * dy - py)


def segment_rect_clearance(segment, rect):
    """Exact minimum Euclidean distance between a 2D line segment and an (x1, y1, x2, y2) box."""
    a, b = segment
    x1, y1, x2, y2 = rect
    box = (math.floor(x1), math.floor(y1),
           max(1, math.ceil(x2) - math.floor(x1)),
           max(1, math.ceil(y2) - math.floor(y1)))
    if cv2.clipLine(box, a, b)[0]:
        return 0.0
    endpoint_clear = min(
        math.hypot(max(x1 - px, 0.0, px - x2), max(y1 - py, 0.0, py - y2))
        for px, py in (a, b)
    )
    corner_clear = min(
        _point_segment_dist(cx, cy, a, b)
        for cx, cy in ((x1, y1), (x2, y1), (x1, y2), (x2, y2))
    )
    return min(endpoint_clear, corner_clear)


def explosion_flash(frame):
    """游戏结束时，炸弹的白色光束同时铺到多条屏幕边缘。局部果汁和连切火花不满足。"""
    if frame is None:
        return False
    small = frame[::8, ::8]
    light = cv2.inRange(small, (185, 185, 185), (255, 255, 255))
    if cv2.countNonZero(light) < .08 * light.size:
        return False
    edges = (light[:3], light[-3:], light[:, :3], light[:, -3:])
    return sum(cv2.countNonZero(edge) >= .10 * edge.size for edge in edges) >= 2


def pixel_bombs(frame):
    """Find the dark navy body and red ring of the Plix bomb in the current crop."""
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    height, width = frame.shape[:2]
    # 先按 HSV 颜色和轮廓筛出深蓝色炸弹主体，再在轮廓附近检查红环。
    navy = cv2.inRange(image, (84, 29, 22), (135, 255, 112))
    navy[:round(height * .10), round(width * .86):] = 0
    navy = cv2.morphologyEx(navy, cv2.MORPH_OPEN, KERNEL, iterations=2)
    navy = cv2.morphologyEx(navy, cv2.MORPH_CLOSE, KERNEL, iterations=2)
    for contour in cv2.findContours(navy, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (width * .024 <= min(w, h) <= max(w, h) <= width * .16
                and .67 <= w / h <= 1.52 and cv2.contourArea(contour) >= .55 * w * h):
            continue
        pad = max(3, round(.09 * (w + h)))
        x1, y1, x2, y2 = max(0, x - pad), max(0, y - pad), min(width, x + w + pad), min(height, y + h + pad)
        patch = image[y1:y2, x1:x2]
        red = cv2.inRange(patch, (0, 120, 85), (9, 255, 255)) | cv2.inRange(
            patch, (169, 115, 85), (179, 255, 255))
        if cv2.countNonZero(red) >= .055 * red.size:
            yield (x1, y1, x2, y2)


# 【汇报 05】同帧去重。按分数降序比较两个普通果框，交集面积除以并集面积就是 IoU。
# 两个 60×60 的框沿水平方向错开 20 像素，IoU=2400/4800=0.5，双方都可保留。
def distinct_fruits(observations):
    """同一颗水果被同时认成两种水果时，只用较可信的框建立轨迹。"""
    kept = []
    for label, rect, confidence in sorted(observations, key=lambda item: -item[2]):
        x, y, a, b = rect
        area = (a - x) * (b - y)
        for other, (u, v, c, d), _ in kept:
            # 石榴的连切规则独立。炸弹在调用前就已分开，不会被水果过滤掉。
            # 复核后原来两个不同标签可能都变成 peach，因此同名重复框也要合并。
            if 'pomegranate' in (label, other):
                continue
            overlap = max(0, min(a, c) - max(x, u)) * max(0, min(b, d) - max(y, v))
            union = area + (c - u) * (d - v) - overlap
            # 只合并位置和大小几乎相同的框，普通遮挡保留两颗水果。
            if union > 0 and overlap >= .80 * union:
                break
        else:
            kept.append((label, rect, confidence))
    return kept


def confirmed_pomegranate(track, height):
    """大石榴能连切。红色果汁或西瓜切面偶尔会被误认，低分框先等三次观测。"""
    return (track.label == 'pomegranate' and track.confidence >= POMEGRANATE_CONFIDENCE
            and (track.swipes > 0 or (min(track.size) >= height * .13
                                      and (track.confidence >= POMEGRANATE_FAST_CONFIDENCE or track.consecutive >= 3))))


# 【汇报 05】跨帧关联。优先选预计中心更近、面积变化更小的配对，并防止一框同时分给两条轨迹。
def associated(tracks, observations, tick, ttl):
    # 观测值由类别、检测框和置信度组成。返回仍在保留期内的旧轨迹与新建轨迹。
    # 短暂遮挡时保留轨迹状态，后续框再次出现可以接回原轨迹。
    alive = [track for track in tracks if 0 <= tick - track.tick <= ttl]
    choices = []
    for i, track in enumerate(alive):
        dt = tick - track.tick
        tx, ty = track.center
        tw, th = track.size
        vx, vy = track.vx * dt, track.vy * dt
        for j, (label, rect, confidence) in enumerate(observations):
            if (track.label == 'pomegranate') != (label == 'pomegranate'):
                continue
            # 即使只隔一帧，也不能让不同类别的框继承已登记过拖动的轨迹。
            # 否则新水果会被当成补切，又因类别与当时不同而永远等不到第一刀。
            if track.swipes and label != track.swipe_label:
                continue
            if (label != track.label and not (label in CITRUS_LABELS and track.label in CITRUS_LABELS)
                    and ((label in ROTATING_FRUITS and confidence < FRUIT_CONFIDENCE)
                         or (track.label in ROTATING_FRUITS and track.confidence < FRUIT_CONFIDENCE))):
                continue
            x, y = center_of(rect)
            w, h = rect[2] - rect[0], rect[3] - rect[1]
            if min(w, h, tw, th) <= 0:
                continue
            # 同类水果也可能接连经过一个位置。间隔几帧后若旧果按速度已飞远，
            # 不能只因新框靠近旧坐标就把出刀次数带过去。给测速误差和重力留出余量。
            if track.swipes and label != 'pomegranate' and dt >= 3:
                error = math.hypot(x - tx - vx, y - ty - vy - .5 * BASE_GRAVITY * dt * dt)
                if error > max(20, .65 * max(tw, th)) + 3 * dt:
                    continue
            # 用速度外推轨迹中心，同时允许用上次实测中心匹配，使用后者时加 3 像素代价。
            # 匹配半径随框大小和间隔放宽，框面积变化则以对数比例大小计入分数。
            scale = abs(math.log((w * h) / (tw * th)))
            distance = min(math.hypot(x - tx - vx, y - ty - vy), math.hypot(x - tx, y - ty) + 3)
            radius = max(20, min(98, 0.51 * max(w, h, tw, th) + 6.2 * dt))
            if distance <= radius and scale < 1.2:
                choices.append((distance / radius + 0.34 * scale, i, j))
    # 按分数从低到高匹配，每条轨迹和每个检测框只使用一次。
    seen_tracks, seen_detections = set(), set()
    for _, i, j in sorted(choices):
        if i in seen_tracks or j in seen_detections:
            continue
        alive[i].update(*observations[j], tick)
        seen_tracks.add(i)
        seen_detections.add(j)
    for j, (label, rect, confidence) in enumerate(observations):
        if j not in seen_detections:
            center = center_of(rect)
            alive.append(Track(label, rect, center, center, tick, confidence))
    return alive


# 【汇报 07】把炸弹现在到未来可能经过的位置用一个矩形包住。上升转下落时也要考虑最高点。
def hazard_envelope(track, tick, horizon=6, shape=None, *, start_offset=0.0):
    # 输入是炸弹轨迹、当前时刻和向前预测的刻度数。结合抛物线重力加速度估算拖动时间窗内的运动包络，
    # 若炸弹刚出现尚未测得速度，则额外向各方向（尤其向上抛起方向）扩展不确定度安全区。
    x1, y1, x2, y2 = track.rect
    age = max(0.0, tick - track.tick)
    future = age + horizon
    t0 = min(future, max(0.0, age + start_offset))
    g = gravity_for(shape)
    vx, vy = min(16.0, max(-16.0, track.vx)), min(16.0, max(-16.0, track.vy))
    pad = max(11.0, 0.15 * max(track.size)) + 0.65 * age

    sample_ts = [t0, future]
    if t0 <= age <= future:
        sample_ts.append(age)
    if g > 0 and vy < 0:
        t_apex = -vy / g
        if t0 < t_apex < future:
            sample_ts.append(t_apex)
    dxs = [vx * t for t in sample_ts]
    dys = [vy * t + 0.5 * g * t * t for t in sample_ts]

    extra_left = extra_right = extra_top = extra_bottom = 0.0
    if track.observations < 2 and abs(track.vx) < 1e-4 and abs(track.vy) < 1e-4:
        span = min(8.0, future)
        extra_left = extra_right = 5.0 + 2.6 * span
        extra_top = 8.0 + 4.8 * span
        extra_bottom = 5.0 + 2.2 * span
    elif track.observations < 2:
        pad += 4.0

    left = math.floor(x1 + min(dxs) - pad - extra_left)
    top = math.floor(y1 + min(dys) - pad - extra_top)
    right = math.ceil(x2 + max(dxs) + pad + extra_right)
    bottom = math.ceil(y2 + max(dys) + pad + extra_bottom)
    return left, top, right - left, bottom - top


def crosses_hazard(path, hazards):
    # path 只有起点和终点，clipLine 检查整条线段是否进入矩形，因而能发现两端都在外面的横穿。
    return any(cv2.clipLine(rect, *path)[0] for rect in hazards)


# 【汇报 08】把拖动按时间分段。逐段比较同一时刻鼠标和炸弹的位置，检查移动中的交汇。
def crosses_moving_bomb(path, cursor, bombs, shape, *, lead_ticks, steps, step_ticks, duration_ticks,
                        approach_ticks=.72):
    """Check each timed mouse segment against the bomb at the same time."""
    if not bombs:
        return False

    start, end = path
    points = [*(tuple(a + (b - a) * step / steps for a, b in zip(start, end))
                for step in range(steps + 1)), end]
    times = [*(approach_ticks + step * step_ticks for step in range(steps + 1)),
             approach_ticks + duration_ticks]
    gravity = gravity_for(shape)
    for rect, vx, vy in bombs:
        x1, y1, x2, y2 = rect
        pad = max(12.0, .18 * max(x2 - x1, y2 - y1)) + .50 * math.hypot(vx, vy)
        left, top = math.floor(x1 - pad), math.floor(y1 - pad)
        bounds = left, top, math.ceil(x2 + pad) - left + 1, math.ceil(y2 + pad) - top + 1
        relative = []
        for (x, y), delay in zip(points, times):
            tick = max(0.0, lead_ticks + delay)
            relative.append((round(x - vx * tick), round(y - vy * tick - .5 * gravity * tick * tick)))
        if any(cv2.clipLine(bounds, a, b)[0] for a, b in zip(relative, relative[1:])):
            return True
    return False


def _point_in_rect(point, rect):
    px, py = point
    rx, ry, rw, rh = rect
    return rx <= px <= rx + rw and ry <= py <= ry + rh


def safe_orientation(path, shape, hazards, accept_path, cursor, approach_hazards=None):
    height, width = shape[:2]
    if not all(9 <= x < width - 9 and height * .09 <= y < height - 5 for x, y in path):
        return None
    if crosses_hazard(path, hazards):
        return None
    # 移向起点时鼠标左键处于松开状态（不会切到任何目标），因此无需禁止空移跨越屏幕中段炸弹，
    # 仅需确保按下左键的落刀起点本身不在炸弹危险包络内，以减少多颗炸弹分散时的误拦截。
    start_hazards = hazards if approach_hazards is None else approach_hazards
    choices = (path,) if cursor is None else sorted(
        (path, path[::-1]), key=lambda candidate: math.dist(cursor, candidate[0]))
    for candidate in choices:
        if accept_path is not None and not accept_path(*candidate):
            continue
        if not any(_point_in_rect(candidate[0], rect) for rect in start_hazards):
            return candidate
    return None


def pair_path(first, second):
    track, x, y, *_ = first
    other, xx, yy, *_ = second
    # 输入是两颗已确认水果各自的轨迹和预测中心。先限制中心距离和垂直间隔，
    # 再沿中心连线向两端各延长一截，保证切线穿过两个中心。避让由 safe_orientation() 检查。
    distance = math.hypot(xx - x, yy - y)
    if not 34 <= distance <= 124 or abs(yy - y) > max(25, .70 * distance):
        return None
    dx, dy = (xx - x) / distance, (yy - y) / distance
    left = max(16, min(29, .45 * min(track.size)))
    right = max(16, min(29, .45 * min(other.size)))
    return ((round(x - dx * left), round(y - dy * left)),
            (round(xx + dx * right), round(yy + dy * right)))


def _unit_segment(cx, cy, ux, uy, length):
    dx, dy = ux * length, uy * length
    return ((round(cx - dx), round(cy - dy)),
            (round(cx + dx), round(cy + dy)))


# 【汇报 07】这里只生成备选线段。调用者还会检查边界、暂停按钮、炸弹和局部图像。
def _fruit_paths(candidate, companions, tick):
    track, x, y, special, nearby_bombs = candidate
    w, h = track.size
    # 香蕉窄而弯。横放时从上下穿过，竖放时左右切，避免沿着长边擦过去。
    # 无贴近炸弹时才优先给香蕉单独出刀；路线仍须经过边界和避障复查。
    if track.label == 'banana' and not nearby_bombs and not track.swipes:
        reach = min(59, max(36, .48 * max(w, h)))
        ux, uy = (0, 1) if w > h else (1, 0)
        yield _unit_segment(x, y, ux, uy, reach), ((track, False),)
    # 仅在两颗水果周围都没有邻近炸弹且未曾与炸弹纠缠时才允许双果连切，避免长连线擦碰炸弹。
    if (not special and not nearby_bombs and not track.bomb_entangled
            and not track.swipes and track.observations >= 2 and track.tick == tick):
        for companion in companions:
            other, _, _, other_special, other_bombs = companion
            if (other_special or other_bombs or other.bomb_entangled or tick < other.guard_deferred_until
                    or tick < track.guard_deferred_until
                    or other.swipes or other.observations < 2 or other.tick != tick):
                continue
            path = pair_path(candidate, companion)
            if path is not None:
                yield path, ((track, False), (other, False))

    reach = min(94, max(43, .44 * min(w, h))) if special else min(44, max(19, .53 * min(w, h)))

    # 若周围存在邻近炸弹，将落刀点偏置到水果背离炸弹的外侧安全边缘，并采用紧凑切向手术刀短划。
    if nearby_bombs:
        _, bx, by, gap_lead, _ = min(nearby_bombs, key=lambda item: item[0])
        away_dx = away_dy = 0.0
        for dist_b, b_cx, b_cy, gap_b, _ in nearby_bombs:
            if gap_b < 95.0 or dist_b == min(item[0] for item in nearby_bombs):
                weight = 1.0 / max(18.0, dist_b) ** 1.5
                away_dx += (x - b_cx) * weight
                away_dy += (y - b_cy) * weight
        if math.hypot(away_dx, away_dy) <= 1e-5:
            away_dx, away_dy = x - bx, y - by
        dist = math.hypot(away_dx, away_dy)
        if dist > 1e-3:
            ux, uy = away_dx / dist, away_dy / dist
            tx, ty = -uy, ux
            if special:
                for shift_frac in (0.28, 0.36, 0.16):
                    sx = x + ux * shift_frac * min(w, h)
                    sy = y + uy * shift_frac * min(w, h)
                    for size in (0.76, 1.0):
                        yield _unit_segment(sx, sy, tx, ty, reach * size), ((track, True),)
                        for rot in (0.42, -0.42):
                            rx = tx * math.cos(rot) - ty * math.sin(rot)
                            ry = tx * math.sin(rot) + ty * math.cos(rot)
                            yield _unit_segment(sx, sy, rx, ry, reach * size), ((track, True),)
            else:
                if gap_lead < 42.0:
                    shift_fracs = (0.30, 0.37, 0.20)
                    sizes = (0.50, 0.66, 0.84)
                elif gap_lead < 105.0:
                    shift_fracs = (0.18, 0.26, 0.0)
                    sizes = (0.68, 0.88, 1.0)
                else:
                    shift_fracs = (0.0,)
                    sizes = (0.76, 1.0)
                for shift_frac in shift_fracs:
                    sx = x + ux * shift_frac * min(w, h)
                    sy = y + uy * shift_frac * min(w, h)
                    for size in sizes:
                        yield _unit_segment(sx, sy, tx, ty, reach * size), ((track, False),)
                        for rot in (0.42, -0.42):
                            rx = tx * math.cos(rot) - ty * math.sin(rot)
                            ry = tx * math.sin(rot) + ty * math.cos(rot)
                            yield _unit_segment(sx, sy, rx, ry, reach * size), ((track, False),)

    # 常规多角度单目标候选路线（大石榴按累计出刀次数轮换切角，高速多角度反复连切）。
    if special:
        pome_angles = (
            (0.0, 0.0, 0.92),
            (-0.55, -0.10 * h, 0.92),
            (0.55, 0.10 * h, 0.92),
            (1.35, 0.0, 0.88),
            (-1.35, 0.0, 0.88),
            (0.0, -0.18 * h, 0.88),
        )
        # 被拦下的刀路不会增加 swipes。下一帧换角度，并重新执行全部复查。
        rot_idx = (track.swipes + track.blocked_paths) % len(pome_angles)
        directions = pome_angles[rot_idx:] + pome_angles[:rot_idx]
    else:
        directions = ((0, 0, 1), (-.72, 0, 1), (.72, 0, 1), (0, 0, .67))
    if not special and track.observations >= 2 and track.tick == tick:
        directions = (*directions, (3.0, 0, 1), (-3.0, 0, 1), (3.0, 0, .65), (-3.0, 0, .65))
    if track.swipes and track.label in REPEATED_RETRY_LABELS and not nearby_bombs:
        # 补切时优先换一个角度穿过中心，避免反复沿同一方向划过旋转中的水果。
        retry_slope = (3.0, -.72, .72)[(track.swipes - 1) % 3]
        if track.label == 'banana':
            retry_slope = (-.72, .72)[(track.swipes - 1) % 2]
        directions = sorted(directions, key=lambda direction: direction[0] != retry_slope)
    for slope, offset_y, size in directions:
        dx = reach * size / math.hypot(1, slope)
        path = ((round(x - dx), round(y + offset_y - dx * slope)),
                (round(x + dx), round(y + offset_y + dx * slope)))
        yield path, ((track, special),)


def stable_flying_fruit(track, tick):
    """旧框可能只露出半颗。用最近的两次尺寸和多帧运动重新核实，避免永久沿用旧框。"""
    if (track.tick != tick or track.previous_size is None or track.coherent_updates < 2
            or min(track.confidence, track.previous_confidence) < .45
            or track.observations - track.swipe_observation < 3
            or tick - track.swipe_tick < 10):
        return False
    w, h = track.size
    pw, ph = track.previous_size
    sw, sh = track.swipe_size
    return (.85 <= w / pw <= 1.18 and .85 <= h / ph <= 1.18
            and .75 <= w * h / (sw * sh) <= 3.0
            and math.dist(track.center, track.swipe_center) >= max(20, .45 * min(w, h)))


# 【汇报 06】普通首刀和补切条件不同。已切过的轨迹还要核对间隔、类别和继续飞行的证据。
def swipe_wait_reason(track, tick, *, retry_verified=False):
    """返回这条轨迹还缺哪个出刀条件。空字符串表示可以继续检查刀路。"""
    # 最近 7 个刻度内必须有明确的单帧位移或连续多帧的同向运动。
    # 到首次中心的最大净位移还要达到 4.5 像素和框短边的 8% 中较大的值，滤除轻微抖动。
    if tick - track.movement_tick > 7 or track.max_displacement < max(4.5, .08 * min(track.size)):
        return '补切位移不足' if track.swipes else '位移不足'
    if not track.swipes:
        return ''
    if track.label != track.swipe_label:
        return '补切类别变化'
    if track.label in REPEATED_RETRY_LABELS:
        if tick - track.swipe_tick < REPEATED_RETRY_COOLDOWN:
            return '补切冷却'
        return '' if ready_to_retry_fruit(track, tick) else '补切连续性不足'
    if track.swipes > 2 and (track.swipes >= 5 or not stable_flying_fruit(track, tick)):
        return '补切次数上限'
    if tick - track.swipe_tick < 5:
        return '补切冷却'
    # 桃子的颜色补框只用来接回轨迹。如果已经切了两次，第三刀要有两次可靠识别，
    # 避免刚切开的桃子短暂被识别为整果时跟着补刀。
    if track.confidence < .36 or (track.label == 'peach' and track.swipes >= 2 and track.previous_confidence < .36):
        return '补切置信度不足'
    # 过顶点由升转落（passed_apex）也属于正常飞行。超过常规两次补切需通过上面的额外检查。
    if track.observations - track.swipe_observation < 2 and not retry_verified:
        return '补切观察不足'
    w, h = track.size
    old_w, old_h = track.swipe_size
    old_x, old_y = track.swipe_velocity
    horiz_agree = track.vx * old_x
    direction_agrees = horiz_agree + track.vy * old_y >= 0
    passed_apex = old_y < 0 <= track.vy and horiz_agree >= -0.85
    if not .68 <= w * h / (old_w * old_h) <= 1.45 and not stable_flying_fruit(track, tick):
        return '补切尺寸变化'
    if not (direction_agrees or passed_apex):
        return '补切方向变化'
    if math.dist(track.center, track.swipe_center) < max(9, .15 * min(w, h)):
        return '补切位移不足'
    return ''


def ready_to_swipe(track, tick, *, retry_verified=False):
    track.wait_reason = swipe_wait_reason(track, tick, retry_verified=retry_verified)
    return not track.wait_reason


def ready_to_retry_fruit(track, tick):
    # 持续补切仍须有当前检测。一次高置信度观测，或两次普通置信度观测，才算重新确认。
    new_observations = track.observations - track.swipe_observation
    if (track.tick != tick or tick - track.swipe_tick < REPEATED_RETRY_COOLDOWN
            or track.label != track.swipe_label or new_observations < 1
            or track.confidence < (.52 if new_observations == 1 else .36)):
        return False

    w, h = track.size
    old_w, old_h = track.swipe_size
    old_vx, old_vy = track.swipe_velocity
    horizontal_agreement = track.vx * old_vx
    direction_agrees = horizontal_agreement + track.vy * old_vy >= 0
    passed_apex = old_vy < 0 <= track.vy and horizontal_agreement >= -.8
    return (.65 <= w * h / (old_w * old_h) <= 1.65
            and min(w, h) >= .65 * min(old_w, old_h)
            and (direction_agrees or passed_apex)
            and math.dist(track.center, track.swipe_center) >= max(8, .14 * min(w, h)))


def motion_pixels(frame):
    """运动检测和临出刀匹配共用同一张比例的小图。整倍数缩小走 OpenCV 的快速路径。"""
    h, w = frame.shape[:2]
    # 例如 960×541 仅略去最下方 1 行，不让整幅画面都做非整数面积插值。
    height, width = max(1, h // 4), max(1, w // 4)
    return cv2.resize(frame[:height * 4, :width * 4], (width, height), interpolation=cv2.INTER_AREA)


# 【汇报 05】把检测框换算到缩小的变化图。只看该水果附近的变化比例，远处果汁不参与计算。
def motion_at(mask, rect, shape, *, full_box=False):
    if mask is None:
        return False
    mh, mw = mask.shape
    height, width = shape[:2]
    x, y = center_of(rect)
    # 默认检查中央 64% 宽、64% 高的区域，只有旋转轨迹的额外复核使用全框。
    fraction = .50 if full_box else .32
    half_w, half_h = (rect[2] - rect[0]) * fraction, (rect[3] - rect[1]) * fraction
    a, c = max(0, round((x - half_w) * mw / width)), min(mw, round((x + half_w) * mw / width))
    b, d = max(0, round((y - half_h) * mh / height)), min(mh, round((y + half_h) * mh / height))
    return c > a and d > b and float(mask[b:d, a:c].mean()) >= (.36 if full_box else .24)


def fruit_appearance(pixels, rect, shape):
    """Copy the centre of the detected object, avoiding most of the background."""
    if pixels is None:
        return None
    height, width = pixels.shape[:2]
    x, y = center_of(rect)
    half_w = .30 * (rect[2] - rect[0])
    half_h = .30 * (rect[3] - rect[1])
    a, c = (round(value * width / shape[1]) for value in (x - half_w, x + half_w))
    b, d = (round(value * height / shape[0]) for value in (y - half_h, y + half_h))
    if not (0 <= a < c <= width and 0 <= b < d <= height and min(c - a, d - b) >= 5):
        return None
    patch = pixels[b:d, a:c]
    return patch.copy() if max(cv2.meanStdDev(patch)[1].ravel()) >= 7 else None


# 【汇报 05】保存上一观测的小图作为模板，在邻帧的局部区域搜索。纹理与运动不可靠时返回 None。
def match_moving_fruit(track, pixels, motion, tick, shape, *, verify_motion=True, min_confidence=None):
    """Estimate an object's displacement in a nearby screen frame by matching its texture."""
    if pixels is None:
        return None
    dt = tick - track.tick
    age = abs(dt)
    template = track.appearance
    floor = (.32 if track.observations >= 2 else .50) if min_confidence is None else min_confidence
    rotating = (verify_motion and dt > 0 and track.label in ROTATING_FRUITS
                and track.observations >= 2 and track.confidence >= .48
                and track.tick - track.movement_tick <= FRUIT_RECOVERY_TICKS
                and track.max_displacement >= max(4.5, .08 * min(track.size)))
    max_age = ROTATING_FRUIT_RECOVERY_TICKS if rotating else FRUIT_RECOVERY_TICKS
    if (template is None or not 0 < age <= max_age
            or (verify_motion and (motion is None or (dt > 0 and track.swipes)))
            or track.confidence < floor):
        return None

    h, w = pixels.shape[:2]
    sx, sy = w / shape[1], h / shape[0]
    old_x, old_y = track.center
    x = (old_x + dt * track.vx) * sx
    y = (old_y + dt * track.vy) * sy
    if age > FRUIT_RECOVERY_TICKS:
        y += .5 * gravity_for(shape) * dt * dt * sy
    th, tw = template.shape[:2]
    # Without a reliable speed estimate, look a little farther in all directions.
    margin = 7 + 2 * age if track.observations < 2 else 6 + age
    left = max(0, math.floor(x - tw / 2 - margin))
    top = max(0, math.floor(y - th / 2 - margin))
    right = min(w, math.ceil(x + tw / 2 + margin))
    bottom = min(h, math.ceil(y + th / 2 + margin))
    if right - left < tw or bottom - top < th:
        return None

    search = pixels[top:bottom, left:right]
    best = None
    best_score = .77
    angles = (0, -22, 22, -40, 40) if rotating else (0,)
    for angle in angles:
        sample = template
        strict_match = angle != 0 or age > FRUIT_RECOVERY_TICKS
        if angle:
            # 旋转只用于接回已确认在运动的旧轨迹，颜色和当前位置仍要匹配。
            rotation = cv2.getRotationMatrix2D(((tw - 1) / 2, (th - 1) / 2), angle, 1.0)
            sample = cv2.warpAffine(template, rotation, (tw, th), borderMode=cv2.BORDER_REFLECT_101)
        scores = cv2.matchTemplate(search, sample, cv2.TM_CCOEFF_NORMED)
        _, score, _, (a, b) = cv2.minMaxLoc(scores)
        if score < (best_score if strict_match else .75):
            continue
        if cv2.absdiff(search[b:b + th, a:a + tw], sample).mean() > (27 if strict_match else 32):
            continue
        found = ((left + a + tw / 2) / sx, (top + b + th / 2) / sy)
        dx, dy = found[0] - old_x, found[1] - old_y
        distance = math.hypot(dx, dy)
        if distance > 19 * age or (verify_motion and distance < 6):
            continue
        if strict_match and math.dist(found, (x / sx, y / sy)) > max(10, .28 * min(track.size)) + 2 * age:
            continue
        if verify_motion and not motion_at(motion, tuple(
            value + offset for value, offset in zip(track.rect, (dx, dy, dx, dy))
        ), shape):
            continue
        best = found, (dx / dt, dy / dt)
        if not strict_match:
            return best
        best_score = score
    return best


class ScreenSwipePlanner:
    """Require repeated visual evidence, defer overlapping fruit-bomb pairs until separated, and remember cuts."""

    def __init__(self, *, fruit_confidence=FRUIT_CONFIDENCE, bomb_confidence=BOMB_CONFIDENCE, bomb_verifier=None):
        self.fruit_confidence = fruit_confidence
        self.bomb_confidence = bomb_confidence
        self.bomb_verifier = bomb_verifier
        self.fruits = []
        self.bombs = []
        self.recent_cuts = []
        self.last_swipe = -1000
        self.pending = None
        self._pending_center = None
        self.used_recovery = False
        self.deferred_for_bomb = False
        self.cnn_deferred = False
        self._refresh_bomb_blocked = False
        self.previous_pixels = None
        self.previous_tick = -1000
        self._cached_pixel_bombs = (None, ())
        self.approved_burst = None
        self.wait_reason = ''

    def _frame_pixel_bombs(self, frame):
        if frame is None:
            return ()
        if self._cached_pixel_bombs[0] is frame:
            return self._cached_pixel_bombs[1]
        rects = tuple(pixel_bombs(frame))
        self._cached_pixel_bombs = (frame, rects)
        return rects

    # 【汇报 05】排除静止果汁的辅助证据。画面变化过大时丢弃这份差分结果，不能据此认定水果移动。
    # 返回的是布尔变化图。None 表示没有可用的差分证据，不代表整张图都静止。
    def observe_motion(self, frame, tick):
        if frame is None:
            return None
        # 输入是当前处理图及其时间刻度。先把宽、高各缩到四分之一以减少计算量，
        # 再比较最近一次处理的图。两图须同尺寸、时间间隔为 1～7 个刻度才可比较。
        reduced = motion_pixels(frame)
        previous, previous_tick = self.previous_pixels, self.previous_tick
        self.previous_pixels, self.previous_tick = reduced, tick
        if previous is None or previous.shape != reduced.shape or not 0 < tick - previous_tick <= 7:
            return None
        # 三个通道都在 0～21 就是静止。任一通道达到 22 算发生变化。
        mask = cv2.inRange(cv2.absdiff(reduced, previous), (0, 0, 0), (21, 21, 21)) == 0
        return mask if float(mask.mean()) <= .48 else None

    def pending_is_special(self):
        return bool(self.pending is not None and any(special for _, special in self.pending[1]))

    def build_pomegranate_burst(self, path, shape, frame, tick, accept_path=None):
        """只在最新复查画面没有炸弹、也没有活跃炸弹轨迹时，尝试石榴三连切。"""
        if not self.pending_is_special() or len(self.pending[1]) != 1:
            return None
        hazards, _ = self._fresh_hazards(frame, tick)
        if hazards:
            return None
        track, _ = self.pending[1][0]
        w, h = track.size
        p0, p1 = path
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        seg_len = math.hypot(dx, dy)
        if seg_len < 24.0:
            return None
        nx, ny = -dy / seg_len, dx / seg_len
        shift = min(24.0, 0.16 * min(w, h))
        p2 = (round(p0[0] + nx * shift), round(p0[1] + ny * shift))
        p3 = (round(p1[0] - nx * shift), round(p1[1] - ny * shift))
        height, width = shape[:2]
        chain = (p0, p1, p2, p3)
        if not all(10 <= px < width - 10 and height * .09 <= py < height - 6 for px, py in chain):
            return None
        for i, (seg_a, seg_b) in enumerate(zip(chain, chain[1:])):
            if accept_path is not None and not accept_path(seg_a, seg_b):
                return None
            # 第一段在 _check_swipe 已复查。任一附加段可疑就只执行第一段。
            if i and self.bomb_verifier is not None and self.bomb_verifier.guard_path_has_bomb(
                    frame, (seg_a, seg_b), cleared_bombs=()):
                return None
        return chain

    # 【汇报 05–07】先更新水果与炸弹的轨迹，再筛候选并尝试不同方向的路线。
    # pending 保存待执行对象。即使这里选出了路线，也要等后续实际拖动成功才登记。
    def plan(self, detections, tick, shape, *, accept_path=None, frame=None, lead_ticks=2.7, cursor=None):
        # 每次规划先清除上一轮的待执行对象，避免把上一次的路线带到新画面。
        self.pending = None
        self.wait_reason = '分数或尺寸不足'
        self.approved_burst = None
        self._pending_center = None
        self.used_recovery = False
        self.deferred_for_bomb = False
        self.cnn_deferred = False
        earlier_pixels, earlier_tick = self.previous_pixels, self.previous_tick
        motion = self.observe_motion(frame, tick)
        self._update_tracks(detections, frame, tick, shape, motion, earlier_pixels, earlier_tick)
        if self.bombs and explosion_flash(frame):
            # 爆炸会让整幅画面震动，不能把震动当成新一轮飞行。留下原因供日志回查。
            self.wait_reason = '爆炸动画停刀'
            for track in self.fruits:
                track.wait_reason = self.wait_reason
            return None
        has_pomegranate = any(
            0 <= tick - tr.tick <= 6 and confirmed_pomegranate(tr, shape[0])
            for tr in self.fruits
        )
        cooldown = POMEGRANATE_COOLDOWN if has_pomegranate else FRUIT_COOLDOWN
        if tick - self.last_swipe < cooldown:
            self.wait_reason = '出刀间隔'
            for track in self.fruits:
                track.wait_reason = self.wait_reason
            return None

        ranked, deferred_count, cnn_deferred_count = self._rank_fruits(
            tick, shape, motion, lead_ticks, earlier_pixels, earlier_tick, frame=frame
        )
        drag_offset = max(0.0, lead_ticks - 2.0)
        hazards = [hazard_envelope(track, tick, horizon=max(5.0, lead_ticks + 1.8), shape=shape, start_offset=drag_offset)
                   for track in self.bombs]
        approach_hazards = [hazard_envelope(track, tick, horizon=max(2.2, lead_ticks - .35), shape=shape,
                                            start_offset=max(0.0, lead_ticks - 2.4))
                            for track in self.bombs]

        for index, candidate in enumerate(ranked):
            candidate[0].wait_reason = '刀路受限'
            is_special = candidate[3]
            nearby_bombs = candidate[4]
            if not nearby_bombs:
                raw_choices = []
                for path, tracks in _fruit_paths(candidate, ranked[index + 1:index + 4], tick):
                    chosen = safe_orientation(path, shape, hazards, accept_path, cursor, approach_hazards)
                    if chosen is not None:
                        raw_choices.append((chosen, tracks))
                        if is_special or self.bomb_verifier is None or frame is None or len(raw_choices) >= 4:
                            break
                if not raw_choices:
                    continue
                selected_pair = None
                if is_special or self.bomb_verifier is None or frame is None:
                    selected_pair = raw_choices[0]
                else:
                    verifier = self.bomb_verifier
                    batch_check = getattr(verifier, 'paths_have_bombs', None)
                    paths = [(p, self.cleared_bombs_for_guard(p, frame, tick)) for p, _ in raw_choices]
                    blocked = (batch_check(frame, paths) if batch_check is not None else
                               [verifier.path_has_bomb(frame, p, cleared_bombs=cl)[0] for p, cl in paths])
                    selected_pair = next((pair for pair, veto in zip(raw_choices, blocked) if not veto), None)
                    if selected_pair is None:
                        candidate[0].wait_reason = 'CNN遮挡避弹'
                        cnn_deferred_count += 1
                        deferred_count += 1
                if selected_pair is not None:
                    self.pending = selected_pair
                    self._pending_center = candidate[1:3]
                    self.used_recovery = candidate[0].tick != tick and not is_special
                    return selected_pair[0]
                continue

            # 周围有炸弹时：在所有合法角度中挑选离全部预测炸弹框净距最大的前 6 条外侧手术刀切线并单次批量 CNN 复查。
            choices = []
            bomb_rects = [item[4] for item in nearby_bombs]
            min_required = max(10.0, 0.15 * max(max(r[2] - r[0], r[3] - r[1]) for r in bomb_rects))
            for path, tracks in _fruit_paths(candidate, (), tick):
                chosen = safe_orientation(path, shape, hazards, accept_path, cursor, approach_hazards)
                if chosen is None:
                    continue
                clearance = min(segment_rect_clearance(chosen, brect) for brect in bomb_rects)
                if clearance >= min_required:
                    choices.append((clearance, chosen, tracks))
            choices.sort(key=lambda item: item[0], reverse=True)
            choices = choices[:6]
            best_choice = None
            if choices and (is_special or self.bomb_verifier is None or frame is None):
                # 贴弹石榴只在已通过净距和轨迹检查的候选里切换。
                slot = candidate[0].blocked_paths % len(choices) if is_special else 0
                best_choice = choices[slot][1:]
            elif choices:
                verifier = self.bomb_verifier
                batch_check = getattr(verifier, 'paths_have_bombs', None)
                paths = [(path, self.cleared_bombs_for_guard(path, frame, tick)) for _, path, _ in choices]
                blocked = (batch_check(frame, paths) if batch_check is not None else
                           [verifier.path_has_bomb(frame, path, cleared_bombs=cleared)[0]
                            for path, cleared in paths])
                best_choice = next((choice[1:] for choice, veto in zip(choices, blocked) if not veto), None)
                if best_choice is None:
                    candidate[0].wait_reason = 'CNN遮挡避弹'
                    cnn_deferred_count += 1
            if best_choice is not None:
                self.pending = best_choice
                self._pending_center = candidate[1:3]
                self.used_recovery = candidate[0].tick != tick and not is_special
                return best_choice[0]
            deferred_count += 1

        self.cnn_deferred = cnn_deferred_count > 0
        self.deferred_for_bomb = deferred_count > 0
        if self.cnn_deferred:
            self.wait_reason = 'CNN遮挡避弹'
        elif self.deferred_for_bomb:
            self.wait_reason = '果弹接近或重叠'
        elif ranked:
            self.wait_reason = '刀路受限'
        return None

    def defer_blocked_fruit(self, tick):
        # 单个炸弹或局部复查发现的遮挡也可能让同一目标一直排第一。
        # 只调整优先级，场上没有其他可切水果时，原目标仍能照常重新接受完整复查。
        if self.pending is not None:
            for track, _ in self.pending[1]:
                track.blocked_paths += 1
                track.guard_deferred_until = tick + 7

    # 【汇报 05】把水果和炸弹分开跟踪。颜色规则补到的炸弹也参与避障，水果去重不会删除炸弹。
    def _update_tracks(self, detections, frame, tick, shape, motion, earlier_pixels, earlier_tick):
        width = shape[1]
        fruit_observations, bomb_observations = [], []
        for item in detections:
            w, h = item.size
            if item.label == 'bomb':
                if item.confidence >= self.bomb_confidence:
                    bomb_observations.append(('bomb', item.rect, item.confidence))
                continue
            floor = max(BOMB_CONFIDENCE, self.fruit_confidence - .04)
            if item.label == 'pomegranate':
                floor = POMEGRANATE_CONFIDENCE
            elif item.label in ROTATING_FRUITS and self.fruit_confidence <= FRUIT_CONFIDENCE:
                floor = WEAK_FRUIT_CONFIDENCE
            if item.confidence >= floor and min(w, h) >= max(20, width * .022):
                fruit_observations.append((item.label, item.rect, item.confidence))
        yolo_bomb_centers = [center_of(rect) for _, rect, _ in bomb_observations]
        if frame is not None:
            for rect in self._frame_pixel_bombs(frame):
                x, y = center_of(rect)
                if not any(math.dist((x, y), center_of(existing)) < max(
                    existing[2] - existing[0], existing[3] - existing[1]) * .55
                    for _, existing, _ in bomb_observations):
                    bomb_observations.append(('bomb', rect, .45))
        self.fruits = associated(self.fruits, distinct_fruits(fruit_observations), tick, TRACK_TTL)
        if frame is not None:
            for track in self.fruits:
                if track.tick == tick:
                    track.appearance = fruit_appearance(self.previous_pixels, track.rect, frame.shape)
                elif track.swipes == 1 and tick > track.swipe_tick:
                    track.missed_after_swipe = True
        self.bombs = associated(self.bombs, bomb_observations, tick, BOMB_TTL)
        for bomb in self.bombs:
            if bomb.tick == tick and any(math.dist(bomb.center, yc) <= max(24.0, 0.45 * max(bomb.size)) for yc in yolo_bomb_centers):
                bomb.yolo_confirmed = True
        # 只对颜色补检的目标过滤连续 6 次观测几乎没有移动的色块，保留由 YOLO 确认的炸弹。
        self.bombs = [
            b for b in self.bombs
            if b.yolo_confirmed or b.observations < 6 or b.max_displacement >= 4.0
        ]
        if frame is not None:
            for bomb in self.bombs:
                if bomb.tick == tick:
                    bomb.appearance = fruit_appearance(self.previous_pixels, bomb.rect, frame.shape)
                    # 炸弹首帧出现时立即用上一帧纹理反推初速度，消除首帧零速度避弹盲区。
                    if bomb.observations == 1 and earlier_pixels is not None:
                        match = match_moving_fruit(
                            bomb, earlier_pixels, motion, earlier_tick, shape,
                            verify_motion=False, min_confidence=self.bomb_confidence
                        )
                        if match is not None:
                            _, (bomb.vx, bomb.vy) = match
        # 暂时抑制出刀位置附近新出现的轨迹，减少把碎果或果汁当成新水果。
        self.recent_cuts = [(t, point, radius) for t, point, radius in self.recent_cuts if tick - t <= 8]

    # 【汇报 07】先看水果和炸弹现在及预测时刻的间距，判断等待还是允许尝试外侧短线。
    # 返回值包含是否暂缓，以及规划刀路仍需避让的邻近炸弹。
    def _bomb_conflict(self, track, fx_now, fy_now, fx_lead, fy_lead, vx, vy, special, tick, lead_ticks, shape):
        """Evaluate fruit-bomb overlap and kinematic separation; return (should_defer, nearby_bombs)."""
        active_bombs = [b for b in self.bombs if 0 <= tick - b.tick <= BOMB_TTL]
        if not active_bombs:
            return False, ()

        g = gravity_for(shape)
        wf, hf = track.size
        f_now = (fx_now - wf / 2, fy_now - hf / 2, fx_now + wf / 2, fy_now + hf / 2)
        f_lead = (fx_lead - wf / 2, fy_lead - hf / 2, fx_lead + wf / 2, fy_lead + hf / 2)
        nearby = []
        outside_pair = False
        if (not special and vy < -.35 and len(active_bombs) == 2 and track.tick == tick
                and track.observations >= 3 and track.confidence >= .42
                and all(b.observations >= 2 and tick - b.tick <= 3 for b in active_bombs)):
            margin = max(20.0, .35 * min(wf, hf))
            centers = [[], []]
            for bomb in active_bombs:
                vx_b, vy_b = (min(16.0, max(-16.0, v)) for v in (bomb.vx, bomb.vy))
                age = tick - bomb.tick
                centers[0].append(center_of(predict_rect(bomb.rect, vx_b, vy_b, age, g)))
                centers[1].append(center_of(predict_rect(bomb.rect, vx_b, vy_b, age + lead_ticks, g)))
            side = _bomb_pair_side((fx_now, fy_now), centers[0], margin)
            outside_pair = side != 0 and side == _bomb_pair_side((fx_lead, fy_lead), centers[1], margin)

        for bomb in active_bombs:
            age = max(0.0, tick - bomb.tick)
            bvx, bvy = min(16.0, max(-16.0, bomb.vx)), min(16.0, max(-16.0, bomb.vy))
            bw, bh = bomb.size
            b_now = predict_rect(bomb.rect, bvx, bvy, age, g)
            b_lead = predict_rect(bomb.rect, bvx, bvy, age + lead_ticks, g)
            bx_now, by_now = center_of(b_now)
            bx_lead, by_lead = center_of(b_lead)
            dist_lead = math.hypot(fx_lead - bx_lead, fy_lead - by_lead)
            gap_now = rect_gap(f_now, b_now)
            gap_lead = rect_gap(f_lead, b_lead)

            if gap_lead < 180.0 or gap_now < 180.0:
                nearby.append((dist_lead, bx_lead, by_lead, gap_lead, b_lead))

            if special:
                # 大石榴悬停时间充足，当炸弹正穿过石榴核心时暂缓几个刻度，避免贴弹切割。
                if math.hypot(fx_lead - bx_lead, fy_lead - by_lead) < 0.24 * min(wf, hf) + 0.35 * max(bw, bh):
                    return True, nearby
                continue

            scale = 0.5 * (max(wf, hf) + max(bw, bh))
            sample_taus = (0.0, 0.5 * lead_ticks, lead_ticks, lead_ticks + 2.4)
            min_exec_gap = min(
                rect_gap(predict_rect(f_now, vx, vy, tau, g), predict_rect(b_now, bvx, bvy, tau, g))
                for tau in sample_taus
            )
            center_dist_now = math.hypot(fx_now - bx_now, fy_now - by_now)
            min_exec_center_dist = min(
                math.hypot(*[a - b for a, b in zip(
                    center_of(predict_rect(f_now, vx, vy, tau, g)),
                    center_of(predict_rect(b_now, bvx, bvy, tau, g))
                )])
                for tau in sample_taus
            )
            if gap_now < max(36.0, 0.62 * scale) or min_exec_gap < max(30.0, 0.52 * scale):
                track.bomb_entangled = True

            # 0. 炸弹刚露头首帧且尚未测出速度：若果弹较近且水果尚未落入底线挽救区，先观察一帧测准炸弹速度。
            unmeasured = bomb.observations < 2 and abs(bvx) < 1e-4 and abs(bvy) < 1e-4
            if unmeasured and gap_now < max(34.0, 0.60 * scale) and fy_lead < shape[0] * 0.72:
                return True, nearby

            # 1. 核心重叠硬锁：仅当炸弹盖住水果大半主体（连水果外侧边缘都无法安全露出）时才绝对禁切。
            if center_dist_now < 0.56 * scale or min_exec_center_dist < 0.60 * scale:
                return True, nearby

            # 2. 区分“拖动中交汇”和“抬起鼠标后才交汇”。只有当前帧实测且
            # 直到拖动结束仍隔着一段明显空隙，才允许提前规划；仍须复查实际路线。
            cdist = max(1.0, center_dist_now)
            sep_rate = ((fx_now - bx_now) * (vx - bvx) + (fy_now - by_now) * (vy - bvy)) / cdist
            min_cross_gap = min(
                rect_gap(predict_rect(f_now, vx, vy, tau, g), predict_rect(b_now, bvx, bvy, tau, g))
                for tau in (4.0, 8.0, 11.0)
            )
            measured = (bomb.tick == track.tick == tick and bomb.observations >= 3
                        and track.observations >= 3 and track.confidence >= .42
                        and track.coherent_updates >= 2)
            clear_until_release = (measured and min_exec_gap >= max(36., .55 * scale)
                                   and gap_now >= scale and gap_lead >= .8 * scale)
            if (sep_rate < -0.40 and min_cross_gap < max(20.0, 0.34 * scale)
                    and fy_lead < shape[0] * 0.76 and not clear_until_release):
                return True, nearby

            # 3. 分阶段近距解锁策略（解决“果弹贴得太近直到掉出屏幕都不切”的问题）：
            #    - 上升期：滞空时间充足，贴近伴生时优先等待过顶点分离；但已确认平行且留有净距时允许切外侧。
            #    - 顶点/中段下落期：若果弹极近但正在快速拉开，稍等几帧拿更大安全角；若平行贴近不下分，直接用外侧偏心短切解决！
            #    - 低位挽救区（y >= 62% 屏高且正在下落）：不再继续等待分离，只要外侧半边水果露出即可偏心短切救果。
            companion = gap_now < max(40.0, 0.68 * scale) or (
                track.bomb_entangled and gap_now < max(48.0, 0.82 * scale)
            )
            if companion:
                if track.observations < 2:
                    return True, nearby
                rising = vy < -0.35 and fy_now > shape[0] * 0.18
                if rising:
                    widely_diverging = (
                        sep_rate > 0.30
                        and gap_now >= max(42.0, 0.72 * scale)
                        and gap_lead >= max(46.0, 0.78 * scale)
                    )
                    steady_rising_gap = (
                        track.observations >= 3
                        and sep_rate >= -0.08
                        and gap_now >= max(24.0, 0.42 * scale)
                        and min_exec_gap >= max(24.0, 0.42 * scale)
                    )
                    parallel_exterior = (outside_pair and sep_rate >= -.10
                                         and gap_now >= max(26.0, .46 * scale)
                                         and gap_lead >= max(26.0, .46 * scale)
                                         and min_exec_gap >= max(26.0, .46 * scale))
                    # 单枚炸弹与水果并排上升时，不能仅因间距小就等到整颗掉下去。
                    # 只接受连续实测、明显分离、相对速度很小的两条轨迹。
                    # 后面仍要避开整段炸弹运动包络，并在最新画面上复查刀路。
                    alongside = (
                        len(active_bombs) == 1 and measured
                        and bvy < -.35 and math.hypot(vx - bvx, vy - bvy) <= 1.8
                        and sep_rate >= -.08 and abs(fx_now - bx_now) >= .85 * scale
                        and min(gap_now, min_exec_gap) >= max(12., .2 * scale)
                    )
                    # 斜向分开时，矩形的两个角可能还很近。只有中心已经分开、
                    # 后续间距还在扩大且全程留有空隙时，才尝试背离炸弹的短线。
                    opening = (measured and sep_rate > .5 and min_exec_center_dist > 1.2 * scale
                               and min_exec_gap >= max(9., .12 * scale)
                               and gap_lead >= max(20., .24 * scale))
                    if not (widely_diverging or steady_rising_gap or parallel_exterior or alongside or opening):
                        return True, nearby
                elif fy_lead < shape[0] * 0.62:
                    # 顶点至中段下落：正在快速分离且当前仍贴得很紧时再等片刻；平行贴近则直接放行外侧手术刀短切。
                    still_opening_up = sep_rate > 0.38 and gap_lead < max(14.0, 0.22 * scale)
                    ready_outer_cut = (
                        not still_opening_up
                        and center_dist_now >= 0.64 * scale
                        and min_exec_center_dist >= 0.66 * scale
                        and (sep_rate >= -0.25 or gap_lead >= max(18.0, 0.30 * scale))
                    )
                    if not ready_outer_cut:
                        return True, nearby
                else:
                    # 低位下落挽救区：不再等待，只要外侧果肉安全露出即允许外侧切向短切。
                    if center_dist_now < 0.58 * scale or min_exec_center_dist < 0.60 * scale:
                        return True, nearby

        return False, tuple(nearby)

    # 【汇报 06】低分目标需要更多运动证据。越界、贴弹等原因写入 wait_reason，暂停时可以追查。
    def _rank_fruits(self, tick, shape, motion, lead_ticks, earlier_pixels, earlier_tick, frame=None):
        height, width = shape[:2]
        g = gravity_for(shape)
        has_active_bombs = any(0 <= tick - b.tick <= BOMB_TTL for b in self.bombs)
        candidates = []
        deferred_count = 0
        cnn_deferred_count = 0

        for track in self.fruits:
            is_pome_track = confirmed_pomegranate(track, height)
            # 只记录当前画面中目标的等待原因。不要让已经消失的轨迹覆盖这项统计。
            if track.tick == tick:
                self.wait_reason = track.wait_reason = '等待连续确认'
            # 未确认的低分石榴也不能按普通水果出刀。
            if (track.label == 'pomegranate' and track.confidence < POMEGRANATE_FAST_CONFIDENCE
                    and not is_pome_track):
                continue
            # 切开后，半块果肉可能在原轨迹旁产生一个短命的低分新框。
            # 先观察三次，仍须通过下方的位移、运动和避障检查。已出刀的轨迹沿用补切逻辑。
            if (not is_pome_track and not track.swipes and track.confidence < FRUIT_FAST_CONFIDENCE
                    and track.coherent_updates < 2
                    and not (track.tick == tick and rotating_travel(track, motion, shape))):
                track.wait_reason = '低分运动未确认'
                continue
            if not is_pome_track and track.confidence < self.fruit_confidence:
                # 普通水果也可能连续多帧只差几百分才达标。仅在轨迹稳定且画面
                # 和上一帧纹理都能确认运动时允许首刀，不放宽自定义门槛。
                track.wait_reason = '低分画面未确认'
                if (self.fruit_confidence > FRUIT_CONFIDENCE
                        or track.tick != tick or track.swipes
                        or track.coherent_updates < 2 or not motion_at(motion, track.rect, shape)):
                    continue
                previous_match = match_moving_fruit(
                    track, earlier_pixels, motion, earlier_tick, shape, min_confidence=WEAK_FRUIT_CONFIDENCE
                )
                if previous_match is None:
                    continue
            w, h = track.size
            special = is_pome_track
            x_now, y_now = track.center
            vx, vy = track.vx, track.vy
            recovered = track.tick != tick
            if not recovered and not special:
                _, _, vx, vy = aiming_motion(track, shape)
            if recovered:
                if special:
                    # 大石榴连切火花闪烁可能引起 1～2 帧短暂漏检，允许在 6 个刻度内沿悬停中心继续连切不断刀。
                    dt_pome = tick - track.tick
                    if not 0 < dt_pome <= 6:
                        continue
                    x_now = track.center[0] + max(-18.0, min(18.0, vx * dt_pome * 0.5))
                    y_now = track.center[1] + max(-18.0, min(18.0, vy * dt_pome * 0.5))
                else:
                    match = match_moving_fruit(track, self.previous_pixels, motion, tick, shape)
                    if match is None:
                        continue
                    (x_now, y_now), (vx, vy) = match
                    if frame is not None and recovered_fragment(frame, track, (x_now, y_now)):
                        continue

            immediate = special
            if not recovered and track.observations == 1 and not special:
                if motion_at(motion, track.rect, shape):
                    match = match_moving_fruit(track, earlier_pixels, motion, earlier_tick, shape)
                    if match is not None:
                        _, (vx, vy) = match
                    # 仅在场内无活跃炸弹，且首帧已明确测出正在下落（或高置信度非底部盲冲）时才允许首帧快切；
                    # 若场内存在炸弹或目标正从底部高速上冲，强制多观察至少 1～2 帧，防止遮挡漏检伴生炸弹。
                    if not has_active_bombs:
                        if match is not None:
                            immediate = vy > -1.2 or y_now < height * 0.62
                        else:
                            immediate = track.confidence >= .72 and y_now < height * 0.58

            if track.observations < 2 and not (immediate or recovered):
                continue

            # 底边半个框又恰逢重复帧会低估上升速度。只等下一次真实移动，
            # 正常上升和正在下落的目标仍按原节奏规划。
            if (not special and not recovered and not track.swipes and vy < -1
                    and track.rect[3] >= height - 2 and track.motion_history
                    and math.dist(track.center, track.motion_history[-1][1:]) < 1):
                self.wait_reason = track.wait_reason = '底边重复帧'
                continue

            # 刚从屏幕底部高速上抛的波次（仍有充足滞空时间），若观测不足 3 次且场内有炸弹或紧贴底边，先观察一帧。
            if (not special and not recovered and track.observations < 3
                    and vy < -2.2 and y_now > height * (0.66 if has_active_bombs else 0.78)):
                self.wait_reason = track.wait_reason = '底部上抛观察'
                if has_active_bombs:
                    deferred_count += 1
                continue

            if special:
                if track.swipe_tick is not None and tick - track.swipe_tick < POMEGRANATE_COOLDOWN:
                    continue
            else:
                retry_verified = (track.label not in REPEATED_RETRY_LABELS
                                  and track.swipes == 1 and track.missed_after_swipe
                                  and tick - track.swipe_tick >= 7 and track.confidence >= .55
                                  and track.observations - track.swipe_observation == 1
                                  and match_moving_fruit(track, earlier_pixels, motion, earlier_tick, shape) is not None)
                if not (immediate or recovered) and not ready_to_swipe(track, tick, retry_verified=retry_verified):
                    self.wait_reason = track.wait_reason
                    continue
                if not track.swipes and any(
                    min(math.dist(point, (x_now, y_now)), math.dist(point, track.center)) < radius
                    for _, point, radius in self.recent_cuts
                ):
                    self.wait_reason = track.wait_reason = '刚切过该位置'
                    continue

            x, y = x_now, y_now
            if not special:
                # 结合重力加速度补偿截图到拖动中点的延迟，提高下落与顶点附近瞄准精度。
                # 【汇报 06】lead_ticks 是预计到鼠标划过中点的时间。先预测位移再限幅，避免跳框导致瞄准偏得太远。
                dx = min(43.0, max(-43.0, lead_ticks * vx))
                dy = min(52.0, max(-49.0, lead_ticks * vy + 0.5 * g * lead_ticks * lead_ticks))
                x += dx
                y += dy
            if not (17 < x < width - 17 and height * .10 < y < height - 17):
                self.wait_reason = track.wait_reason = '预计落点越界'
                continue

            defer, nearby_bombs = self._bomb_conflict(
                track, x_now, y_now, x, y, vx, vy, special, tick, lead_ticks, shape
            )
            if defer:
                track.wait_reason = '果弹接近或重叠'
                deferred_count += 1
                continue

            # 曾与炸弹重叠/伴生、如今已下落分离的水果给予优先级加成，确保分离后及时切掉不漏果。
            separated_bonus = 0.16 if (track.bomb_entangled and vy >= 0 and not track.swipes) else 0.0
            priority = (track.confidence + (y / height * .54 if vy > 0 else 0)
                        + separated_bonus
                        + (.12 if track.label == 'banana' and not track.swipes and not nearby_bombs else 0)
                        + (.4 if special else 0) - (.13 if track.swipes and not special else 0))
            if track.swipes > 1 and track.label in REPEATED_RETRY_LABELS:
                priority -= .18
            track.wait_reason = '优先处理其他水果'
            candidates.append(((not recovered, tick >= track.guard_deferred_until,
                                special or not track.swipes, priority),
                               (track, x, y, special, nearby_bombs)))

        ranked = [candidate for _, candidate in sorted(candidates, key=lambda item: item[0], reverse=True)]
        if self.bomb_verifier is not None and frame is not None and ranked:
            from bomb_verifier import _mask_cleared_bombs, fruit_neighborhood_patch

            known_bombs = [
                predict_rect(b.rect, min(16.0, max(-16.0, b.vx)), min(16.0, max(-16.0, b.vy)),
                             max(0.0, tick - b.tick), g)
                for b in self.bombs if 0 <= tick - b.tick <= BOMB_TTL
            ]
            masked_for_fruits = _mask_cleared_bombs(frame, known_bombs) if known_bombs else frame
            check_indices = []
            patches = []
            for idx, (track, x, y, special, nearby_bombs) in enumerate(ranked):
                if special:
                    continue
                wf, hf = track.size
                box = track.rect if track.tick == tick else (x - wf / 2, y - hf / 2, x + wf / 2, y + hf / 2)
                check_indices.append(idx)
                patches.append(fruit_neighborhood_patch(masked_for_fruits, box))
            if patches:
                probs = self.bomb_verifier.predict_probs(patches)
                blocked_indices = set()
                for idx, prob in zip(check_indices, probs):
                    track = ranked[idx][0]
                    if prob >= self.bomb_verifier.threshold:
                        track.bomb_entangled = True
                        if track.vy < 0.25 or prob >= max(0.56, self.bomb_verifier.threshold + 0.08):
                            blocked_indices.add(idx)
                            track.wait_reason = 'CNN遮挡避弹'
                            cnn_deferred_count += 1
                            deferred_count += 1
                if blocked_indices:
                    ranked = [cand for idx, cand in enumerate(ranked) if idx not in blocked_indices]
        return ranked, deferred_count, cnn_deferred_count

    def cleared_bombs_for_guard(self, path, frame, tick):
        """Return known bomb boxes on frame/tracks that have already been geometrically cleared by path."""
        g = gravity_for(frame.shape if frame is not None else None)
        known = [
            predict_rect(b.rect, min(16.0, max(-16.0, b.vx)), min(16.0, max(-16.0, b.vy)),
                         max(0.0, tick - b.tick), g)
            for b in self.bombs if 0 <= tick - b.tick <= BOMB_TTL
        ]
        if frame is not None:
            known.extend(self._frame_pixel_bombs(frame))
        return [rect for rect in known if segment_rect_clearance(path, rect) >= 10.0]

    def _fresh_hazards(self, frame, tick):
        shape = frame.shape if frame is not None else None
        active = [track for track in self.bombs if 0 <= tick - track.tick <= BOMB_TTL]
        hazards = [hazard_envelope(track, tick, horizon=5.2, shape=shape) for track in active]
        approach_hazards = [hazard_envelope(track, tick, horizon=2.6, shape=shape) for track in active]
        for x1, y1, x2, y2 in self._frame_pixel_bombs(frame):
            # pixel_bombs 内部已含约 9% 外扩边距，这里不再叠加过大双重边距，避免封死邻近水果外侧切线。
            pad = max(9, round(.12 * max(x2 - x1, y2 - y1)))
            box = (x1 - pad, y1 - pad, x2 - x1 + 2 * pad, y2 - y1 + 2 * pad)
            hazards.append(box)
            approach_hazards.append(box)
        return hazards, approach_hazards

    def fresh_bomb_motion(self, frame, tick):
        # 用新截图校正已有炸弹轨迹。无法可靠配对的框仍由原来的静态避让处理。
        gravity = gravity_for(frame.shape)
        rects = self._frame_pixel_bombs(frame)
        choices = []
        for i, track in enumerate(self.bombs):
            age = tick - track.tick
            if not .8 <= age <= 7:
                continue
            tw, th = track.size
            if min(tw, th) <= 0:
                continue
            expected = center_of(predict_rect(track.rect, track.vx, track.vy, age, gravity))
            for j, rect in enumerate(rects):
                w, h = rect[2] - rect[0], rect[3] - rect[1]
                center = center_of(rect)
                distance = math.dist(center, expected)
                dx, dy = center[0] - track.center[0], center[1] - track.center[1]
                if (.50 <= w * h / (tw * th) <= 1.9 and distance <= max(18, .60 * max(w, h))
                        and 3 <= math.hypot(dx, dy) <= 23 * age):
                    choices.append((distance, i, j, dx / age, dy / age + .5 * gravity * age))

        motions = []
        matched_tracks, matched_rects = set(), set()
        for _, i, j, vx, vy in sorted(choices):
            if i not in matched_tracks and j not in matched_rects:
                motions.append((rects[j], vx, vy))
                matched_tracks.add(i)
                matched_rects.add(j)
        return motions

    # 【汇报 08】最后一张图也可能刚出现新炸弹。检查起点和整条线段，任何一项不通过都不能划。
    def clear_before_swipe(self, path, cursor, frame, tick):
        # 结合新截图的颜色扫描和已跟踪炸弹的预测位置，分别检查按键起点与拖动路线。
        if self._refresh_bomb_blocked:
            self._refresh_bomb_blocked = False
            return False
        if self.bombs and explosion_flash(frame):
            return False
        hazards, approach_hazards = self._fresh_hazards(frame, tick)
        return (not any(_point_in_rect(path[0], rect) for rect in approach_hazards)
                and not crosses_hazard(path, hazards))

    # 【汇报 08】从复查截图找目标新位置。移动原有路线以保留避让偏移，修正后仍需再检查安全性。
    def refresh_swipe(self, path, cursor, frame, frame_tick, lead_ticks, accept_path):
        """Move a single-fruit swipe to its position in the frame used for the final bomb check."""
        self._refresh_bomb_blocked = False
        if self.pending is None or len(self.pending[1]) != 1:
            return path
        track, special = self.pending[1][0]
        if special:
            return path

        age = frame_tick - track.tick
        match = None
        if track.appearance is not None and 0 < age <= FRUIT_RECOVERY_TICKS:
            reduced = motion_pixels(frame)
            match = match_moving_fruit(track, reduced, None, frame_tick, frame.shape, verify_motion=False)
        g = gravity_for(frame.shape)
        # 两张图只差一个刻度时，模板移动一格就相当于约 4 像素的速度误差。
        # 轨迹稳定才增加历史观测的权重。间隔更长时保留原来的双帧预测。
        raw = (*track.center, track.vx, track.vy)
        aim = raw if self.used_recovery else aiming_motion(track, frame.shape, smooth=age == 1)
        stable = aim != raw
        px, py, pvx, pvy = aim
        if match is not None:
            (x, y), (vx, vy) = match
            # 模板算的是这段时间里的平均速度，先补偿重力，换算到复查时刻。
            vy += .5 * g * age
            if track.observations >= 2 and age <= 3:
                # 模板匹配与预测都换算到复查截图的时刻，再合并位置和速度。
                prior_x = px + pvx * age
                prior_y = py + pvy * age + .5 * g * age ** 2
                weight = .30 if stable else .50
                x = prior_x + weight * (x - prior_x)
                y = prior_y + weight * (y - prior_y)
                vx = pvx + weight * (vx - pvx)
                vy = (1 - weight) * (pvy + g * age) + weight * vy
        elif (not self.used_recovery and track.observations >= 2 and 0 <= age <= 4
              and math.hypot(track.vx, track.vy) <= 23):
            # 香蕉旋转、纯色果肉或没有更新帧时，纹理可能对不上。
            # 从上一次实测位置重新计算到刀路中点的总时间，不再照搬旧的瞄准点。
            x, y, vx, vy = px, py, pvx, pvy
            lead_ticks += age
        else:
            return path
        target_x = x + min(52.0, max(-52.0, lead_ticks * vx))
        target_y = y + min(72.0, max(-72.0, lead_ticks * vy + 0.5 * g * lead_ticks * lead_ticks))

        # 平移原刀路，保留规划时为绕开炸弹而留出的偏移。
        middle_x, middle_y = self._pending_center or center_of((*path[0], *path[1]))
        dx = round(target_x - middle_x)
        dy = round(target_y - middle_y)
        candidate = path if math.hypot(dx, dy) < (2 if stable else 4) else tuple((px + dx, py + dy) for px, py in path)
        unblocked = safe_orientation(candidate, frame.shape, (), accept_path, cursor)
        # 从检测到落刀可能已经过了几帧。水果还在板内，但平移后的长刀路可能
        # 伸出边界。只有画面中没有炸弹时，才试一条穿过同一目标的短线。
        if unblocked is None and not self.bombs and not self._frame_pixel_bombs(frame):
            reach = max(18, min(30, .40 * min(track.size)))
            for ux, uy in ((1, 0), (0, 1)):
                shorter = _unit_segment(target_x, target_y, ux, uy, reach)
                unblocked = safe_orientation(shorter, frame.shape, (), accept_path, cursor)
                if unblocked is not None:
                    candidate = shorter
                    break
        if unblocked is None:
            return None

        # 仅当复查帧上炸弹真正盖住水果核心时才直接拒绝；贴近但外侧露出的水果交由平移后的偏心刀路与 hazards 几何检验。
        wf, hf = track.size
        for bx1, by1, bx2, by2 in self._frame_pixel_bombs(frame):
            scale = 0.5 * (max(wf, hf) + max(bx2 - bx1, by2 - by1))
            if math.dist((target_x, target_y), center_of((bx1, by1, bx2, by2))) < 0.54 * scale:
                self._refresh_bomb_blocked = True
                return unblocked

        hazards, approach_hazards = self._fresh_hazards(frame, frame_tick)
        safe_choice = safe_orientation(candidate, frame.shape, hazards, accept_path, cursor, approach_hazards)
        if safe_choice is not None:
            return safe_choice
        self._refresh_bomb_blocked = True
        return unblocked

    def apply_refreshed_path(self, original, refreshed):
        if self.pending is not None and self.pending[0] == original:
            self.pending = (refreshed, self.pending[1])

    # 【汇报 10】在真实操作中由主循环在拖动完成后调用。核对路线实际覆盖的轨迹，再更新冷却记录。
    def confirm_swipe(self, path, tick, *, strokes=1, impact_tick=None):
        # 如果当前路径与待执行的路径不一致，就不能给原轨迹登记这次拖动。
        if self.pending is None or path != self.pending[0]:
            return ()
        self.last_swipe = tick
        recorded = []
        # 下一颗水果仍可按原节奏处理，同一颗水果的补切从鼠标划过中点开始计时。
        cut_tick = tick if impact_tick is None else max(tick, impact_tick)
        for track, special in self.pending[1]:
            if not special:
                point = center_of((*path[0], *path[1]))
                if len(self.pending[1]) > 1:
                    # 双果共用一条线，分别检查每颗在拖动时的预计位置。
                    # 已经飞出线段范围的那颗仍有首刀资格，不把规划当成实际覆盖。
                    (ax, ay), (bx, by) = path
                    dx, dy = bx - ax, by - ay
                    dt = max(0, cut_tick - track.tick)
                    x, y = center_of(predict_rect(track.rect, track.vx, track.vy, dt, BASE_GRAVITY))
                    ratio = ((x - ax) * dx + (y - ay) * dy) / max(1, dx * dx + dy * dy)
                    t = min(1., max(0., ratio))
                    point = (ax + t * dx, ay + t * dy)
                    if impact_tick is not None and math.dist((x, y), point) > .5 * min(track.size):
                        continue
                self.recent_cuts.append((cut_tick, point, max(16, .55 * min(track.size))))
            track.motion_history = ()
            track.blocked_paths = 0
            track.swipe_tick = tick if special else cut_tick
            track.swipe_center = center_of((*path[0], *path[1])) if self.used_recovery else track.center
            track.swipe_size = track.size
            track.swipe_label = track.label
            track.swipe_velocity = track.vx, track.vy
            track.swipe_observation = track.observations
            track.swipes += max(1, int(strokes))
            recorded.append(track)
        self.pending = None
        return tuple(recorded)
