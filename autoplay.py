"""Screen-only YOLO detection, swipe planning, benchmarking and video recording."""

import argparse
import csv
import math
import os
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from session import GameSession, GameWindowClosed


ROOT = Path(__file__).resolve().parent
LEVELS = ('easy', 'normal', 'hard')
THEMES = ('grove', 'dusk', 'lagoon')
COLORS = {'apple': (120, 120, 249), 'orange': (105, 171, 255), 'lemon': (134, 222, 245),
          'kiwi': (137, 214, 170), 'watermelon': (208, 135, 244), 'bomb': (116, 116, 246)}


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    # 检测框使用当前输入画面的像素坐标，依次为左、上、右、下。
    rect: tuple[float, float, float, float]

    @property
    def center(self):
        x1, y1, x2, y2 = self.rect
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def size(self):
        x1, y1, x2, y2 = self.rect
        return x2 - x1, y2 - y1


# 【汇报 03】菜单 4 复用这里的 Detector。下方 SwipePlanner 服务于本地游戏，屏幕模式另用 ScreenSwipePlanner。
class Detector:
    def __init__(self, weights, device, imgsz, *, confidence=0.21):
        os.environ.setdefault('YOLO_OFFLINE', 'true')
        import torch
        from ultralytics import YOLO

        if not weights.is_file():
            raise FileNotFoundError(f'Weights not found: {weights}')
        self.model = YOLO(str(weights), task='detect')
        self.device = device or ('0' if torch.cuda.is_available() else 'cpu')
        self.imgsz = imgsz
        self.confidence = confidence
        self._screen_graph = None

    def warm_screen(self):
        """屏幕模式启动时准备固定尺寸推理。其他游戏和训练评估继续使用通用接口。"""
        from screen_inference import prepare_graph

        sample = np.zeros((540, 960, 3), dtype=np.uint8)
        self._screen_graph = None
        self.detect(sample)
        self._screen_graph = prepare_graph(self.model.predictor, sample)

    # 输入一张 BGR 画面，返回本帧所有候选。每个 Detection 携带类别、置信度、左上和右下坐标。
    # 同一帧内合并重复检测，跨帧身份与运动判断交给 screen_policy.py。
    def detect(self, frame):
        if self._screen_graph is not None:
            try:
                return self._boxes(self._screen_graph.predict(frame))
            except (RuntimeError, ValueError, AttributeError, TypeError) as error:
                # 尺寸改变或当前设备无法回放时，必须重新推理本帧，不能复用上一张图的结果。
                self._screen_graph = None
                print(f'已恢复普通 YOLO 推理，原因是 {error}', flush=True)
        # 输入是当前截图。YOLO 先按置信度筛查，再对同类别重叠框做非极大值抑制。
        # IoU 是两框交集面积除以并集面积。阈值 0.55 用于抑制重叠过大的低置信度框。
        # 跨帧是否属于同一颗水果，由 screen_policy.py 的轨迹关联计算。
        batch = self.model.predict(frame, imgsz=self.imgsz, conf=self.confidence, iou=0.55,
                                   device=self.device, verbose=False)
        return self._boxes(batch[0])

    @staticmethod
    def _boxes(result):
        # 将模型张量转为 Detection 对象，屏幕版和本地版共用这个接口。
        records = result.boxes.data.cpu().numpy()
        return [Detection(result.names[int(kind)], float(conf), tuple(map(float, (x1, y1, x2, y2))))
                for x1, y1, x2, y2, conf, kind in records]


class SwipePlanner:
    def __init__(self, avoid_bombs=True, *, fruit_confidence=0.32):
        self.avoid_bombs = avoid_bombs
        self.fruit_confidence = fruit_confidence
        self.previous = []
        self.previous_tick = None

    def velocity(self, detection, tick):
        if self.previous_tick is None or tick <= self.previous_tick or tick - self.previous_tick > 12:
            return 0.0, 0.0
        candidates = [item for item in self.previous if item.label == detection.label]
        if not candidates:
            return 0.0, 0.0
        x, y = detection.center
        old_x, old_y = min(candidates, key=lambda item: math.dist(item.center, (x, y))).center
        elapsed = tick - self.previous_tick
        dx, dy = (x - old_x) / elapsed, (y - old_y) / elapsed
        if math.hypot(dx, dy) > 20:
            return 0.0, 0.0
        return dx, dy

    def plan(self, detections, tick, shape, *, accept_path=None):
        height, width = shape[:2]
        fruit = []
        hazards = []
        for item in detections:
            vx, vy = self.velocity(item, tick)
            if item.label == 'bomb':
                x1, y1, x2, y2 = item.rect
                # Cover the predicted motion through the end of the drag.
                pad = 10
                left = math.floor(x1 + min(0, 5 * vx) - pad)
                top = math.floor(y1 + min(0, 5 * vy) - pad)
                right = math.ceil(x2 + max(0, 5 * vx) + pad)
                bottom = math.ceil(y2 + max(0, 5 * vy) + pad)
                hazards.append((left, top, right - left, bottom - top))
            elif item.confidence >= self.fruit_confidence:
                x, y = item.center
                w, h = item.size
                if h >= 25 and w >= 25 and 70 < y < height - 33:
                    urgency = (y / height) * (0.8 if vy > 0 else 0.05)
                    fruit.append((item.confidence + urgency, x + vx * 2.8, y + vy * 2.8, w, h))
        self.previous = detections
        self.previous_tick = tick
        for _, x, y, w, h in sorted(fruit, reverse=True):
            reach = max(19, min(36, 0.40 * max(w, h)))
            for slope in (0.0, -0.6, 0.6, 1.4, -1.4):
                scale = reach / math.hypot(1, slope)
                start = (round(x - scale), round(y - scale * slope))
                end = (round(x + scale), round(y + scale * slope))
                if not all(10 <= px < width - 10 and 62 <= py < height - 4 for px, py in (start, end)):
                    continue
                if accept_path is not None and not accept_path(start, end):
                    continue
                if self.avoid_bombs and any(cv2.clipLine(rect, start, end)[0] for rect in hazards):
                    continue
                return start, end
        return None


def overlay(frame, boxes, policy, difficulty, inference_ms, action_count):
    image = cv2.copyMakeBorder(frame, 0, 55, 0, 0, cv2.BORDER_CONSTANT, value=(34, 28, 17))
    height = frame.shape[0]
    for item in boxes:
        x1, y1, x2, y2 = map(round, item.rect)
        color = COLORS.get(item.label, (255, 255, 255))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        text = f'{item.label} {item.confidence:.2f}'
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        text_y = max(73, y1)
        cv2.rectangle(image, (x1, text_y - h - 6), (x1 + w + 8, text_y), (34, 28, 17), -1)
        cv2.putText(image, text, (x1 + 4, text_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    color = (167, 238, 221)
    cv2.putText(image, 'YOLO11  /  AUTO PLAY', (23, height + 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    caption = f'{difficulty.upper()}    {policy.upper()}    {inference_ms:.1f} ms / detection    {action_count} mouse swipes'
    cv2.putText(image, caption, (23, height + 43), cv2.FONT_HERSHEY_SIMPLEX,
                0.43, (180, 203, 195), 1, cv2.LINE_AA)
    return image


class Recorder:
    def __init__(self, path, fps=30):
        self.path = path
        self.fps = fps
        self.process = None

    def write(self, frame):
        if self.process is None:
            from imageio_ffmpeg import get_ffmpeg_exe

            height, width = frame.shape[:2]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.process = subprocess.Popen([
                get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
                '-pix_fmt', 'bgr24', '-s', f'{width}x{height}', '-r', str(self.fps),
                '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20',
                '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                '-movflags', '+faststart', str(self.path),
            ], stdin=subprocess.PIPE)
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        if self.process is not None:
            self.process.stdin.close()
            code = self.process.wait()
            if code:
                raise RuntimeError(f'Video encoder exited with status {code}')


def play_round(detector, difficulty, theme, seed, seconds, policy, *, visible=False, realtime=False, recorder=None):
    planner = SwipePlanner(avoid_bombs=policy == 'avoid')
    timings = []
    swipes = 0
    last_tick = None
    video_frames = 0
    last_video_frame = None
    with GameSession(difficulty, theme, seed, seconds, visible=visible, realtime=realtime) as session:
        while True:
            frame, done = session.frame()
            tick = session.tick
            if realtime and last_tick is not None and tick - last_tick < 2 and not done:
                time.sleep(0.002)
                continue
            last_tick = tick
            if done:
                if recorder is not None:
                    if last_video_frame is not None:
                        for _ in range(seconds * recorder.fps - video_frames):
                            recorder.write(last_video_frame)
                    end = overlay(frame, [], policy, difficulty, statistics.median(timings), swipes)
                    for _ in range(3 * recorder.fps):
                        recorder.write(end)
                result = session.metrics()
                if visible:
                    time.sleep(3)
                break
            begin = time.perf_counter()
            boxes = detector.detect(frame)
            timings.append((time.perf_counter() - begin) * 1000)
            path = planner.plan(boxes, tick, frame.shape)
            if path is not None and session.swipe(*path):
                swipes += 1
            if recorder is not None and (tick + 1) // 2 > video_frames:
                last_video_frame = overlay(frame, boxes, policy, difficulty, timings[-1], swipes)
                scheduled_frames = min(seconds * recorder.fps, (tick + 1) // 2)
                for _ in range(scheduled_frames - video_frames):
                    recorder.write(last_video_frame)
                video_frames = scheduled_frames
    assert result['fruit_cut'] + result['fruit_missed'] == result['fruit_spawned']
    assert 0 <= result['bomb_hit'] <= result['bomb_spawned']
    return {
        'difficulty': difficulty, 'theme': theme, 'seed': seed, 'seconds': seconds, 'policy': policy,
        **result, 'swipes': swipes, 'frames': len(timings),
        'fruit_cut_rate': result['fruit_cut'] / max(1, result['fruit_spawned']),
        'fruit_miss_rate': result['fruit_missed'] / max(1, result['fruit_spawned']),
        'bomb_hit_rate': result['bomb_hit'] / result['bomb_spawned'] if result['bomb_spawned'] else '',
        'median_detection_ms': round(statistics.median(timings), 3),
    }


def benchmark(detector, seconds, repeats, output):
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    for level_index, level in enumerate(LEVELS):
        for index in range(repeats):
            seed = 764901 + 2503 * index + 953 * level_index
            theme = THEMES[index % len(THEMES)]
            for policy in ('direct', 'avoid'):
                row = play_round(detector, level, theme, seed, seconds, policy)
                rows.append(row)
                with output.open('w', newline='', encoding='utf-8') as file:
                    writer = csv.DictWriter(file, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                print(f'{level:6} {policy:6} {seed} | {row["fruit_cut"]}/{row["fruit_spawned"]} fruit '
                      f'| {row["bomb_hit"]}/{row["bomb_spawned"]} bombs | {row["score"]} points', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('play', 'benchmark', 'demo'), nargs='?', default='play')
    parser.add_argument('--weights', type=Path, default=ROOT / 'weights' / 'best.pt')
    parser.add_argument('--imgsz', type=int, default=512)
    parser.add_argument('--device')
    parser.add_argument('--seconds', type=int)
    parser.add_argument('--difficulty', choices=LEVELS, default='normal')
    parser.add_argument('--theme', choices=THEMES, default='grove')
    parser.add_argument('--seed', type=int, default=584172)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--policy', choices=('avoid', 'direct'), default='avoid')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    default_seconds = {'play': 60, 'benchmark': 24, 'demo': 72}
    seconds = default_seconds[args.mode] if args.seconds is None else args.seconds
    if seconds < 6 or args.repeats < 1:
        parser.error('at least six seconds per round and one repeat are required')
    detector = Detector(args.weights.resolve(), args.device, args.imgsz)
    # Exclude model construction and first-kernel warm-up from timed observations.
    detector.detect(np.zeros((540, 848, 3), dtype=np.uint8))
    if args.mode == 'benchmark':
        benchmark(detector, seconds, args.repeats, args.output or ROOT / 'results' / 'application.csv')
        return
    recorder = Recorder(args.output or ROOT / 'deliverables' / 'demo.mp4') if args.mode == 'demo' else None
    try:
        result = play_round(detector, args.difficulty, args.theme, args.seed, seconds, args.policy,
                            visible=args.mode == 'play', realtime=True, recorder=recorder)
        print(result, flush=True)
    except GameWindowClosed:
        print('Game window closed.', flush=True)
    finally:
        if recorder is not None:
            recorder.close()


if __name__ == '__main__':
    main()
