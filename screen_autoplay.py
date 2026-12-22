"""Detect Plix fruit on a full Windows monitor and cut with the system mouse."""

# 菜单 4 的讲解入口。先看 play() 的主循环，再按“汇报 01”到“汇报 10”查找调用处。
# 看同一颗水果如何从检测框变为一次实际拖动，最后看 F8 暂停时如何统计结果。
import argparse
import logging
from logging.handlers import RotatingFileHandler
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from threading import Condition, Thread
import sys
import time

import cv2
import numpy as np

from bomb_verifier import (BombPatchVerifier, DEFAULT_GUARD_PROFILE, DEFAULT_WEIGHTS as VERIFIER_WEIGHTS,
                           GuardProfile)
from fruit_review import load_reviewer, review_fruits
from screen_overlay import DetectionOverlay
from screen_policy import (BOMB_CONFIDENCE, FRUIT_CONFIDENCE, WEAK_FRUIT_CONFIDENCE, ScreenSwipePlanner,
                           crosses_moving_bomb)
from screen_region import (FullscreenControl, LatestScreenCapture, SWIPE_DURATION_MS, SWIPE_MIDPOINT_MS,
                           SWIPE_STEP_MS, SWIPE_STEPS)


ROOT = Path(__file__).resolve().parent
V1_WEIGHTS = ROOT / 'weights' / 'plix.pt'
V2_WEIGHTS = ROOT / 'weights' / 'plix_v2.pt'
LEARNED_WEIGHTS = ROOT / 'weights' / 'plix_self_trained.pt'
FRUIT_LABELS = ('fruit', 'fruits', 'apple', 'greenapple', 'banana', 'coconut', 'dragonfruit', 'kiwi',
                'lemon', 'lime', 'mango', 'orange', 'pear', 'peach', 'pineapple', 'plum', 'strawberry',
                'watermelon', 'pomegranate', 'passionfruit', 'papaya')
BOMB_LABELS = ('bomb', 'bombs', 'bombe', 'bomba')
MAX_TARGET_AGE = .175
MAX_GUARD_AGE = .095


@dataclass(frozen=True)
class _DetectionFrame:
    captured_at: float
    capture_ms: float
    source_shape: tuple
    pixels: np.ndarray
    detections: list
    inference_ms: float


class _LatestInference:
    """Run YOLO continuously while the main thread plans and executes a swipe."""

    def __init__(self, capture, detect):
        self._capture = capture
        self._detect = detect
        self._changed = Condition()
        self._region = None
        self._result = self._error = None
        self._closed = False
        self._busy = False
        self._worker = Thread(target=self._run, name='Plix YOLO', daemon=True)

    def __enter__(self):
        self._worker.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        self._worker.join(timeout=1)

    def select(self, region):
        with self._changed:
            if self._region is not region:
                self._region = region
                self._result = None
                self._changed.notify_all()

    def latest(self, *, after, timeout):
        def ready():
            return (self._closed or self._error is not None or self._region is None
                    or (self._result is not None and self._result.captured_at > after))

        with self._changed:
            if not self._changed.wait_for(ready, timeout):
                return None
            if self._error is not None:
                raise OSError(f'后台识别失败：{self._error}') from self._error
            return None if self._closed else self._result

    def wait_idle(self, timeout):
        with self._changed:
            return self._changed.wait_for(lambda: not self._busy, timeout)

    def replace_detector(self, detect):
        with self._changed:
            if self._region is not None or self._busy:
                raise RuntimeError('Pause inference before replacing its detector.')
            self._detect = detect
            self._result = None

    # 【汇报 03】后台推理线程。把一帧像素与它的截图时间一起传给主循环。
    # 测延迟要从截图算起。若从推理结束算起，就漏掉了模型计算期间水果走过的距离。
    def _run(self):
        captured_at = 0.0
        try:
            while True:
                with self._changed:
                    self._changed.wait_for(lambda: self._closed or self._region is not None)
                    if self._closed:
                        return
                    region = self._region
                # 每秒 60 个轨迹刻度。同一刻度重复推理会覆盖中心，却没有新的时间差
                # 可以测速。只给 YOLO 下一刻度的最新画面，出刀复查仍直接取原始截图。
                after = (round(captured_at * 60) + .5) / 60 if captured_at else 0.
                sample = self._capture.latest(after=after, timeout=.025)
                if sample is None or sample.region is not region:
                    continue
                with self._changed:
                    if self._closed or self._region is not region:
                        continue
                    self._busy = True
                captured_at = sample.captured_at
                pixels = prepare(sample.pixels)
                started = time.perf_counter()
                detections = self._detect(pixels)
                result = _DetectionFrame(captured_at, sample.capture_ms, sample.pixels.shape, pixels,
                                         detections, (time.perf_counter() - started) * 1000)
                with self._changed:
                    if self._region is region and not self._closed:
                        self._result = result
                    self._busy = False
                    self._changed.notify_all()
        except Exception as error:
            with self._changed:
                self._error = error
                self._busy = False
                self._changed.notify_all()


# 【汇报 01】启动项目.bat 选择 4 后运行此文件。先读取参数和模型文件，再进入 play。
def main():
    # 显式指定的 --weights 优先。未指定时按本机已有权重依次选择。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, help='Plix weights, using plix_v2.pt when available')
    parser.add_argument('--imgsz', type=int, help='Inference size, 576 for v2 and 640 for v1 by default')
    parser.add_argument('--seconds', type=float, help='Optional maximum total active time in seconds')
    parser.add_argument('--device')
    parser.add_argument('--dry-run', action='store_true', help='Detect and plan without moving the mouse')
    parser.add_argument('--check-crop', type=Path, help='Save one full-screen screenshot without loading a model')
    parser.add_argument('--fruit', type=read_labels, default=set(FRUIT_LABELS))
    parser.add_argument('--bombs', type=read_labels, default=set(BOMB_LABELS))
    parser.add_argument('--verifier-weights', type=Path, default=VERIFIER_WEIGHTS,
                        help='Lightweight CNN patch bomb verifier weights')
    parser.add_argument('--guard-profile', type=Path, default=DEFAULT_GUARD_PROFILE,
                        help='Optional final bomb-check profile produced by plix_optimize_guard.py')
    parser.add_argument('--no-verifier', action='store_true', help='Disable the pre-swipe CNN bomb verifier')
    parser.add_argument('--no-overlay', action='store_true', help='Hide the on-screen detection boxes')
    args = parser.parse_args()
    # 优先加载自训练进化权重，其次加载 v2 权重，并按权重文件选择默认推理尺寸。
    args.weights = args.weights or (
        LEARNED_WEIGHTS if LEARNED_WEIGHTS.is_file() else V2_WEIGHTS if V2_WEIGHTS.is_file() else V1_WEIGHTS
    )
    if args.imgsz is None:
        args.imgsz = 576 if args.weights.name in (LEARNED_WEIGHTS.name, V2_WEIGHTS.name) else 640
    if sys.platform != 'win32':
        parser.error('Windows is required for screen capture and system mouse controls')
    if args.seconds is not None and not 1 <= args.seconds < float('inf'):
        parser.error('--seconds must be finite and at least 1')
    if args.imgsz < 32:
        parser.error('--imgsz must be at least 32')
    if args.fruit & args.bombs:
        parser.error('fruit and bomb class lists must be disjoint')
    try:
        if args.check_crop:
            capture_once(args.check_crop)
        else:
            play(args)
    except KeyboardInterrupt:
        print('Stopped.')
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


# 【主流程】本函数负责串起各模块。region 是截图区域，boxes 是本帧候选，target 是待复查的线段。
# 单步讲解时从下面的 screen.poll() 开始，跟到 stats.record_drag() 就是一次完整循环。
def play(args):
    # 加载并预热 YOLO。注册 F8 后等待用户在游戏窗口启用。
    if not args.weights.is_file():
        raise FileNotFoundError(f'{args.weights} is missing. Train on the game recording first.')
    print(f'正在加载识别模型 {args.weights.name}…', flush=True)
    from autoplay import Detector

    cv2.setNumThreads(2)
    detector = Detector(args.weights.resolve(), args.device, args.imgsz, confidence=WEAK_FRUIT_CONFIDENCE)
    names = {canonical(name) for name in detector.model.names.values()}
    if not (names & args.bombs and names & args.fruit):
        raise ValueError('The selected model needs at least one actionable fruit class and one bomb class.')
    # 先用一张空图预热模型，再开始处理实时截图。
    print(f'正在预热模型，设备 {detector.device}，推理尺寸 {args.imgsz}。', flush=True)
    detector.warm_screen()
    if load_reviewer() is not None:
        print('已启用桃子、橙子、芒果二次分类和切开碎片过滤。', flush=True)
    else:
        print('缺少 fruit_check.onnx，当前仅使用原检测和运动判断。', flush=True)
    verifier = None
    if not args.no_verifier and args.verifier_weights.is_file():
        profile = None
        if args.guard_profile.is_file():
            try:
                profile = GuardProfile.load(args.guard_profile, args.verifier_weights)
            except (OSError, KeyError, TypeError, ValueError) as error:
                print(f'无法读取避弹配置，使用模型原有设置：{error}', flush=True)
        verifier = BombPatchVerifier(args.verifier_weights.resolve(), detector.device, guard_profile=profile)
        print(f'已启用局部图像块防炸弹 CNN 验证器（{args.verifier_weights.name}，'
              f'规划阈值 {verifier.threshold:.2f}，出刀复查阈值 {verifier.guard_threshold:.2f}）。', flush=True)
        if profile is not None:
            print(f'已加载划切沿线路径复查，局部图块 {profile.side} 像素，阈值 {profile.threshold:.2f}。', flush=True)
    elapsed = 0.0
    swipes = 0
    planner = ScreenSwipePlanner(bomb_verifier=verifier)
    stats = _RunStats(log_activity=True)
    guard_seconds = 0.007
    last_capture = 0.0
    last_region = None
    with (FullscreenControl() as screen, DetectionOverlay(not args.no_overlay) as overlay,
          LatestScreenCapture(with_overlay=None if args.no_overlay else overlay) as capture,
          _LatestInference(capture, detector.detect) as inference):
        print('已就绪。打开 Plix 水果忍者并开局，按 F8 自动锁定木板区域开始或暂停。', flush=True)
        print('已启用底边测速修正和爆炸画面停刀。暂停时显示未出刀的主要原因。', flush=True)
        if args.dry_run:
            print('当前为检测模式，鼠标不会移动。', flush=True)
        while args.seconds is None or elapsed < args.seconds:
            # 【汇报 02】按 F8 后，poll 确定当前前台游戏及木板位置。切换窗口或暂停时清空旧状态。
            screen.poll()
            began = time.perf_counter()
            region = screen.region if screen.armed else None
            # 暂停时停止截图并清空旧轨迹。
            capture.select(region)
            inference.select(region)
            if region is not last_region:
                stats.finish_session()
                overlay.activate(region)
                planner = ScreenSwipePlanner(bomb_verifier=verifier)
                last_capture = 0.0
                last_region = region
            if region is None:
                time.sleep(0.020)
                continue
            # 截图和 YOLO 都在后台运行。鼠标划切后直接取最新识别结果。
            # 【汇报 03】只取比上次更新的结果，避免鼠标操作完成后追着已经过时的帧划。
            sample = inference.latest(after=last_capture, timeout=.025)
            if sample is None:
                elapsed += time.perf_counter() - began
                continue
            captured = last_capture = sample.captured_at
            scaled = sample.pixels
            source_shape = sample.source_shape
            stats.capture_ms.append(sample.capture_ms)
            stats.inference_ms.append(sample.inference_ms)
            # 【汇报 04】整理标签、补检桃子、排除可疑碎片，再显示识别框。
            # 此时还没有决定是否划切。画面过期、位移不足、贴近炸弹都可能阻止后续执行。
            boxes = _game_detections(sample.detections, args.fruit, args.bombs, scaled)
            overlay.show(region, scaled.shape, boxes, captured)

            if time.perf_counter() - captured > MAX_TARGET_AGE:
                stats.actions['识别结果过期'] += 1
                stats.report(boxes, swipes)
                elapsed += time.perf_counter() - began
                continue

            # tick 每秒有 60 个刻度，来源是截图时间。lead 还计入从截图到规划的实际耗时、
            # 二次截图检查估计用时和拖动到中点的时间，供策略根据速度提前瞄准。
            tick = round(captured * 60)
            lead_seconds = time.perf_counter() - captured + guard_seconds + stats.midpoint_seconds
            lead = min(MAX_TARGET_AGE * 60, max(1.0, lead_seconds * 60))
            # 候选线段必须在选区内，且不能穿过右下角的暂停按钮。
            raw_cursor = screen.local_cursor()
            cursor = scale_cursor(raw_cursor, source_shape, scaled.shape)
            def accepts_path(start, end):
                points = screen_path((start, end), scaled.shape, source_shape)
                return (all(region.owns_local_point(point) for point in points)
                        and avoids_controls(start, end, scaled.shape))

            # 【汇报 05–07】plan 依次更新轨迹、筛选运动目标、预测中心、选择避弹路线。
            # 返回 None 表示本轮等待。返回两个端点也仅代表规划成功，鼠标尚未按下。
            target = planner.plan(boxes, tick, scaled.shape, frame=scaled, lead_ticks=lead,
                                  cursor=cursor, accept_path=accepts_path)
            stats.record_targets(planner, tick)
            if target is None:
                stats.record_wait(planner, boxes)
            if target is not None:
                stats.actions['规划'] += 1
                if cursor is None:
                    stats.cancel_plan('无法读取鼠标位置')
                elif args.dry_run:
                    stats.cancel_plan('仅检测模式')
                # 【汇报 08】用更新的图修正落点并再次避弹。只执行整套检查通过的路线。
                if cursor is not None and not args.dry_run:
                    # 如果目标截图或复查截图已过期，本轮放弃出刀，下一轮重新识别。
                    approved, guard_seconds = _check_swipe(
                        capture, planner, target, cursor, captured, guard_seconds, stats, accepts_path, verifier,
                        fallback_frame=scaled,
                    )
                    # 【汇报 09】普通水果走 swipe，石榴多段连切走 swipe_chain。两者都先还原坐标。
                    if approved is not None:
                        refreshed, drag_start = approved
                        planner.apply_refreshed_path(target, refreshed)
                        # 只使用刚才在复查帧中通过检查的连切路线，避免拿旧截图重新规划。
                        burst = planner.approved_burst
                        if burst is not None:
                            chain_pts = screen_path(burst, scaled.shape, source_shape)
                            executed = screen.swipe_chain(chain_pts, expected_region=region)
                            strokes = len(burst) - 1
                        else:
                            path = screen_path(refreshed, scaled.shape, source_shape)
                            executed = screen.swipe(*path, expected_region=region)
                            strokes = 1
                        if executed:
                            # 【汇报 10】只给已实际完成的拖动登记次数。若目标已离开刀路，仍可保留下一次首刀机会。
                            # 鼠标完整执行后才写入出刀记录，供后续重复切割判断使用。
                            impact = stats.record_midpoint(screen, drag_start, strokes)
                            recorded = planner.confirm_swipe(refreshed, tick, strokes=strokes, impact_tick=impact)
                            stats.record_drag(recorded, strokes)
                            swipes += strokes
                            if strokes > 1:
                                stats.actions['石榴连切'] += strokes
                            elif planner.used_recovery:
                                stats.actions['漏检后续切'] += 1
                            stats.swipe_ms.append((time.perf_counter() - drag_start) * 1000)
                        else:
                            stats.cancel_plan('鼠标未执行')

            stats.report(boxes, swipes)
            elapsed += time.perf_counter() - began
    # 退出时停止后台识别、截图，并注销 F8。
    stats.finish_session()
    if args.seconds is not None and elapsed >= args.seconds:
        print(f'已达到 --seconds 设定的 {args.seconds:g} 秒运行上限。', flush=True)
    print(f'已退出。累计运行 {elapsed:.1f} 秒，完成 {swipes} 次划切。', flush=True)


def canonical(label):
    return ''.join(character for character in label.lower() if character.isalnum())


def read_labels(value):
    return {canonical(label.strip()) for label in value.split(',') if label.strip()}


def prepare(frame):
    height, width = frame.shape[:2]
    # 限制策略使用的工作图宽度，按原比例缩放。模型输入尺寸另由 imgsz 指定。
    if width <= 960:
        return frame
    interpolation = cv2.INTER_LINEAR if width < 1920 else cv2.INTER_AREA
    return cv2.resize(frame, (960, round(960 * height / width)), interpolation=interpolation)


def screen_path(path, scaled_shape, source_shape):
    # 路线起终点由策略在缩小后的处理图上生成。用原图与处理图的宽高比例分别还原 x、y。
    # 返回原截图选区内的坐标。桌面绝对坐标由 screen_region.py 再加上选区左上角。
    return tuple((min(source_shape[1] - 1, round(x * source_shape[1] / scaled_shape[1])),
                  min(source_shape[0] - 1, round(y * source_shape[0] / scaled_shape[0])))
                 for x, y in path)


def scale_cursor(cursor, source_shape, scaled_shape):
    # 反向把原选区光标坐标换算到处理图，让光标、目标框和避让区都用同一坐标系。
    if cursor is None:
        return None
    x, y = cursor
    return round(x * scaled_shape[1] / source_shape[1]), round(y * scaled_shape[0] / source_shape[0])


def avoids_controls(start, end, shape):
    height, width = shape[:2]
    left, top = round(width * 0.89), round(height * 0.84)
    # 右下角预留给暂停按钮，拖动线穿过该区域时放弃。
    pause_button = (left, top, width - left, height - top)
    return not cv2.clipLine(pause_button, start, end)[0]


def save_crop(path, frame):
    success, data = cv2.imencode('.png', frame)
    if not success:
        raise OSError('Could not encode screen crop')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())


def capture_once(path):
    print('切到 Plix 水果忍者后按 F8，保存当前显示器整屏截图。', flush=True)
    with FullscreenControl() as screen, LatestScreenCapture() as capture:
        while True:
            screen.poll()
            capture.select(screen.region)
            sample = capture.latest(timeout=.05) if screen.region is not None else None
            if sample is not None:
                save_crop(path, sample.pixels)
                print(f'已保存 {sample.pixels.shape[1]} × {sample.pixels.shape[0]} 截图。', flush=True)
                return
            time.sleep(.025)


def _activity_log():
    """每 30 帧保存一次统计，便于对照实际运行。只记计数和耗时，不保存截图。"""
    logger = logging.getLogger('plix.screen')
    logger.propagate = False
    if not logger.handlers:
        try:
            folder = ROOT / 'results'
            folder.mkdir(exist_ok=True)
            output = RotatingFileHandler(folder / 'plix_screen_activity.log', maxBytes=1_000_000,
                                         backupCount=1, encoding='utf-8')
        except OSError:
            return None
        output.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        logger.addHandler(output)
        logger.setLevel(logging.INFO)
    return logger


class _RunStats:
    def __init__(self, *, log_activity=False):
        self.logger = _activity_log() if log_activity else None
        # 初始估计含空移和按键开销，之后用实际划过中点的时刻校准。
        self.midpoint_seconds = (SWIPE_MIDPOINT_MS + 3) / 1000
        self.capture_ms = []
        self.inference_ms = []
        self.swipe_ms = []
        self.target_ages_ms = []
        self.guard_ages_ms = []
        self.actions = Counter()
        self.targets = defaultdict(Counter)
        self.selected = ()
        # 按轨迹编号累计，跨过 30 帧的日志分段。切换窗口或按 F8 暂停时结算。
        self.visible_frames = Counter()
        self.dragged_ids = set()
        self.wait_counts = defaultdict(Counter)
        self.last_labels = {}

    def record_targets(self, planner, tick):
        """先按编号记录本帧看到和选中的对象。仅有框或刀路都不算鼠标执行。"""
        # 日志文件暂时不可写时，仍然统计实际拖动，供暂停时在控制台核对。
        pending = planner.pending[1] if planner.pending else ()
        self.selected = tuple((tr.track_id, tr.label) for tr, _ in pending)
        for tr, _ in pending:
            counts = self.targets[tr.track_id, tr.label]
            counts['规划'] += 1
            counts['累计登记'] = tr.swipes
        for track in planner.fruits:
            if track.tick != tick:
                continue
            # 爆炸时整幅画面都在动。这些帧保留在详细日志中，不作为可出刀的机会。
            if track.label != 'pomegranate' and track.wait_reason != '爆炸动画停刀':
                self.visible_frames[track.track_id] += 1
                self.last_labels[track.track_id] = track.label
            key = track.track_id, track.label
            self.targets[key]['可见'] += 1
            self.targets[key]['累计登记'] = track.swipes
            if key not in self.selected:
                self.targets[key][track.wait_reason or '等待确认'] += 1

    def cancel_plan(self, reason):
        self.actions[reason] += 1
        for key in self.selected:
            self.targets[key][reason] += 1

    def record_drag(self, recorded, strokes):
        # 只有系统完成拖动后才调用。双果共用一次拖动，分别注明哪些轨迹被登记。
        for key in self.selected:
            counts = self.targets[key]
            counts['拖动'] += strokes
            if len(self.selected) > 1:
                counts['双果共用'] += 1
            if any(tr.track_id == key[0] for tr in recorded):
                counts['累计登记'] += strokes
                if key[1] != 'pomegranate':
                    self.dragged_ids.add(key[0])
            else:
                counts['未登记'] += 1

    def flush_targets(self):
        # 每次写出日志时累加原因，同一编号偶尔被识别为其他品种时仍归为一条轨迹。
        fields = ('可见', '规划', '拖动', '累计登记')
        for (number, label), counts in self.targets.items():
            if label == 'pomegranate' or number in self.dragged_ids:
                continue
            for reason, n in counts.items():
                if reason not in fields and reason not in ('双果共用', '爆炸动画停刀'):
                    self.wait_counts[number][reason] += n
        if self.logger and self.targets:
            parts = []
            for (number, label), counts in self.targets.items():
                summary = ' '.join(f'{name}{counts[name]}' for name in fields)
                reasons = ' '.join(f'{k}{n}' for k, n in counts.items() if k not in fields)
                parts.append(f'#{number} {label} {summary} {reasons}'.rstrip())
            self.logger.info('轨迹 ' + ' | '.join(parts))
        self.targets.clear()
        self.selected = ()

    # 【汇报 10】跨日志分段按轨迹编号汇总。某个编号登记过拖动，不能由此推断游戏已加分。
    def finish_session(self):
        """列出至少看见 5 帧、却从未登记过鼠标拖动的普通轨迹，方便回查日志。"""
        self.flush_targets()
        visible = {number for number, frames in self.visible_frames.items() if frames >= 5}
        missing = sorted(visible - self.dragged_ids)
        if visible:
            line = (f'扣除爆炸停刀画面后，可见至少 5 帧的普通水果轨迹 {len(visible)} 条，'
                    f'已登记拖动 {len(visible) - len(missing)} 条，未登记 {len(missing)} 条。')
            # 控制台只展开可见时间最长的三条，日志仍保留全部编号和逐段记录。
            details = []
            for number in sorted(missing, key=self.visible_frames.get, reverse=True)[:3]:
                causes = self.wait_counts[number].most_common(3)
                reasons = '、'.join(f'{reason} {n} 次' for reason, n in causes) or '未记录到具体原因'
                details.append(f'#{number} {self.last_labels[number]} 可见 {self.visible_frames[number]} 帧，{reasons}')
            print('\n'.join([line, *details]), flush=True)
            if self.logger:
                ids = ' '.join(f'#{number}' for number in missing)
                self.logger.info(line + (f' 未登记编号 {ids}' if ids else ''))
        self.visible_frames.clear()
        self.dragged_ids.clear()
        self.wait_counts.clear()
        self.last_labels.clear()

    def record_wait(self, planner, boxes):
        if any(box.label != 'bomb' for box in boxes):
            self.actions[planner.wait_reason or '等待确认'] += 1

    def record_midpoint(self, screen, drag_start, strokes):
        """返回本刀中点的时间刻度。石榴连切有独立节奏，不计入普通拖动。"""
        if strokes != 1 or screen.last_midpoint is None:
            return None
        elapsed = screen.last_midpoint - drag_start
        if 0 < elapsed < .045:
            self.midpoint_seconds = .8 * self.midpoint_seconds + .2 * elapsed
        return round(screen.last_midpoint * 60)

    def report(self, boxes, swipes):
        if len(self.capture_ms) < 30:
            return
        bombs = sum(item.label == 'bomb' for item in boxes)
        drag = (f', drag {median(self.swipe_ms):.0f} ms, 到中点 {self.midpoint_seconds * 1000:.1f} ms'
                if self.swipe_ms else '')
        ages = f' | 目标帧龄 {median(self.target_ages_ms):.0f} ms' if self.target_ages_ms else ''
        if self.guard_ages_ms:
            ages += f', 避弹帧龄 {median(self.guard_ages_ms):.0f} ms'
        details = ', '.join(f'{label} {count}' for label, count in self.actions.items()) or '没有水果候选'
        line = (f'Fruit {len(boxes) - bombs}, bombs {bombs}, swipes {swipes} | '
                f'capture {median(self.capture_ms):.0f} ms, inference {median(self.inference_ms):.0f} ms{drag} '
                f'| {details}{ages}')
        print(line, flush=True)
        if self.logger and self.actions:
            self.logger.info(line)
        self.flush_targets()
        self.capture_ms.clear()
        self.inference_ms.clear()
        self.swipe_ms.clear()
        self.target_ages_ms.clear()
        self.guard_ages_ms.clear()
        self.actions.clear()


def peach_regions(frame):
    """寻找浅色、带红晕的完整桃子。只用于 Plix 画面的补检。"""
    height, width = frame.shape[:2]
    # 统一缩放到 320 像素宽。这个游戏中一颗完整桃子的直径约为 21 像素。
    small = cv2.resize(frame, (320, round(height * 320 / width)), interpolation=cv2.INTER_LINEAR)
    mask = cv2.inRange(small, (49, 89, 178), (171, 227, 238))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 15 or max(w, h) > 27 or min(w, h) < .73 * max(w, h):
            continue
        if cv2.contourArea(contour) < .56 * w * h:
            continue
        # 完整橙子的外皮通常颜色较均匀。桃子要同时有浅色果皮和偏红的一面。
        patch = small[y:y+h, x:x+w]
        cream = cv2.countNonZero(cv2.inRange(patch, (101, 156, 194), (169, 224, 233)))
        blush = cv2.countNonZero(cv2.inRange(patch, (44, 56, 168), (95, 161, 225)))
        if cream < .105 * w * h or blush < .035 * w * h:
            continue
        # 只检查中间区域，减少木板影响。亮黄果肉、深色果核和橙瓣白纹都要排除。
        core = patch[h//5:h-h//5, w//5:w-w//5]
        hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
        area = core.shape[0] * core.shape[1]
        if (cv2.countNonZero(cv2.inRange(hsv, (10, 55, 182), (29, 130, 233))) < .17 * area
                or cv2.countNonZero(cv2.inRange(hsv, (28, 110, 160), (39, 255, 255))) > .10 * area
                or cv2.countNonZero(cv2.inRange(hsv, (0, 0, 0), (179, 255, 150))) > .08 * area):
            continue
        smooth = cv2.GaussianBlur(core, (3, 3), 0)
        if cv2.absdiff(core, smooth).mean() > 3.8:
            continue
        sx, sy = width / 320, height / small.shape[0]
        yield x * sx, y * sy, (x + w) * sx, (y + h) * sy


def recover_peaches(boxes, frame):
    """只补缺失或低分目标。保留已有可靠检测和全部炸弹，禁止同一位置重复出刀。"""
    from autoplay import Detection

    for rect in peach_regions(frame):
        # 0.30 是规则候选的追踪分数，低于快速出刀门槛，仍需连续观测和运动检查。
        peach = Detection('peach', .30, rect)
        x, y = peach.center
        nearby = [box for box in boxes if abs(box.center[0] - x) < .45 * peach.size[0]
                  and abs(box.center[1] - y) < .45 * peach.size[1]]
        if any(box.label not in ('peach', 'orange', 'mango') or box.confidence >= .30 for box in nearby):
            continue
        boxes = [box for box in boxes if box not in nearby]
        boxes.append(peach)
    return boxes


# 【汇报 04】输入是 YOLO 的 Detection 列表。输出仍是候选框，炸弹会保留下来参与避障。
def _game_detections(detections, fruit_labels, bomb_labels, frame=None):
    # 将模型标签归一化，策略只接收配置中的水果和炸弹。
    boxes = []
    for item in detections:
        label = canonical(item.label)
        if label in bomb_labels:
            boxes.append(replace(item, label='bomb'))
        elif label in fruit_labels:
            boxes.append(replace(item, label=label))
    if frame is None:
        return boxes
    if 'peach' in fruit_labels:
        boxes = recover_peaches(boxes, frame)
    # 补检解决漏框，局部模型再处理高分错标和碎片。炸弹始终保留。
    return review_fruits(boxes, frame, fruit_labels)


def _moving_bomb_safe_path(planner, path, cursor, frame, frame_time, accept_path, verifier,
                           *, midpoint_seconds):
    bombs = planner.fresh_bomb_motion(frame, frame_time * 60)
    if not bombs:
        return path

    def crosses(candidate):
        # 同时检查实测起刀延迟和原有的 12 毫秒延迟，避免加快划切后过早碰到移动目标。
        age = (time.perf_counter() - frame_time) * 60
        setup = max(0, midpoint_seconds * 60 - SWIPE_MIDPOINT_MS * .06)
        return any(crosses_moving_bomb(
            candidate, cursor, bombs, frame.shape, lead_ticks=age, approach_ticks=delay,
            steps=SWIPE_STEPS, step_ticks=SWIPE_STEP_MS * .06, duration_ticks=SWIPE_DURATION_MS * .06
        ) for delay in (setup, .72))

    if not crosses(path):
        return path

    # 反向沿同一条线切仍会经过水果，但到达各位置的时刻和起刀路线不同。
    reverse = path[::-1]
    now_tick = round(time.perf_counter() * 60)
    if (not accept_path(*reverse)
            or not planner.clear_before_swipe(reverse, cursor, frame, now_tick)):
        return None
    if verifier is not None:
        cleared = planner.cleared_bombs_for_guard(reverse, frame, now_tick)
        if verifier.guard_path_has_bomb(frame, reverse, cleared_bombs=cleared):
            return None
    return None if crosses(reverse) else reverse


# 【汇报 08】输入是旧画面上规划的路线，输出为复查通过的路线及时间，或拒绝结果。
# 等待截图也会消耗时间。有炸弹或石榴时必须拿到新帧，过期的路线不交给鼠标。
def _check_swipe(capture, planner, path, cursor, captured, guard_seconds, stats, accept_path, verifier=None,
                 *, fallback_frame=None):
    # 同一张较新的截图先修正瞄准，再做几何避弹与 CNN 局部图块防炸弹复查。
    guard_start = time.perf_counter()
    remaining = captured + MAX_TARGET_AGE - guard_start
    if remaining <= 0:
        stats.cancel_plan('目标过期')
        stats.target_ages_ms.append((guard_start - captured) * 1000)
        return None, guard_seconds
    # 30 Hz 的浏览器要约 33 毫秒才出下一帧。识别提速后若仍只等 15 毫秒，
    # 有炸弹或石榴时就可能每次提前放弃。只在必须有新帧时多等，画面过期仍拒绝。
    require_fresh = bool(planner.bombs or planner.pending_is_special())
    wait_limit = .035 if require_fresh else .015
    fresh = capture.latest(after=captured, timeout=min(wait_limit, remaining))
    if fresh is None:
        if require_fresh or fallback_frame is None or (time.perf_counter() - captured) > MAX_GUARD_AGE:
            stats.cancel_plan('等待新截图')
            return None, guard_seconds
        fresh_scaled = fallback_frame
        fresh_captured_at = captured
    else:
        fresh_scaled = prepare(fresh.pixels)
        fresh_captured_at = fresh.captured_at

    now = time.perf_counter()
    # 等待新画面的时间已经体现在当前帧龄里，不能再算进后续复查耗时。
    lead = (now - fresh_captured_at + guard_seconds + stats.midpoint_seconds) * 60
    is_special = planner.pending_is_special()
    refreshed = planner.refresh_swipe(path, cursor, fresh_scaled, round(fresh_captured_at * 60), lead, accept_path)
    if refreshed is None:
        stats.cancel_plan('水果已到不可切位置')
        return None, guard_seconds
    current_tick = round(time.perf_counter() * 60)
    clear = planner.clear_before_swipe(refreshed, cursor, fresh_scaled, current_tick)
    cnn_blocked = False
    if clear and verifier is not None:
        cleared = planner.cleared_bombs_for_guard(refreshed, fresh_scaled, current_tick)
        cnn_blocked = verifier.guard_path_has_bomb(fresh_scaled, refreshed, cleared_bombs=cleared)
    checked_path = refreshed
    if clear and not cnn_blocked:
        checked_path = _moving_bomb_safe_path(
            planner, refreshed, cursor, fresh_scaled, fresh_captured_at, accept_path,
            verifier, midpoint_seconds=stats.midpoint_seconds,
        )
        if is_special and checked_path is not None:
            planner.approved_burst = planner.build_pomegranate_burst(
                checked_path, fresh_scaled.shape, fresh_scaled, current_tick, accept_path
            )
    drag_start = time.perf_counter()
    guard_seconds = .7 * guard_seconds + .3 * min(.030, drag_start - now)
    target_age = drag_start - captured
    guard_age = drag_start - fresh_captured_at
    stats.target_ages_ms.append(target_age * 1000)
    stats.guard_ages_ms.append(guard_age * 1000)
    if target_age > MAX_TARGET_AGE:
        stats.cancel_plan('目标过期')
    elif guard_age > MAX_GUARD_AGE:
        stats.cancel_plan('避弹画面过期')
    elif not clear or cnn_blocked or checked_path is None:
        reason = '炸弹拦截' if not clear else 'CNN炸弹拦截' if cnn_blocked else '轨迹交汇拦截'
        stats.cancel_plan(reason)
        planner.defer_blocked_fruit(round(captured * 60))
    else:
        if checked_path != refreshed:
            stats.actions['轨迹避弹反向划切'] += 1
        if refreshed != path and refreshed != path[::-1]:
            stats.actions['出刀前修正瞄准'] += 1
        return (checked_path, drag_start), guard_seconds
    return None, guard_seconds


if __name__ == '__main__':
    main()
