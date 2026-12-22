"""Annotate the user-recorded Plix gameplay with YOLO model output.

The game's score, cuts and cursor are from the recorded human play.
Optional yellow arrows visualize planned paths without sending any input.
"""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import cv2

from autoplay import Detector, Recorder, SwipePlanner
from prepare_plix_recordings import IMAGE_SIZE, VIEWPORT
from screen_autoplay import (BOMB_CONFIDENCE, BOMB_LABELS, FRUIT_CONFIDENCE, FRUIT_LABELS,
                             avoids_controls, canonical)
from screen_policy import ScreenSwipePlanner


ROOT = Path(__file__).resolve().parent
DEFAULT_VIDEO = Path('E:/OBS录制/2026-12-07 11-12-28.mp4')
FONT = cv2.FONT_HERSHEY_SIMPLEX
LIGHT = (230, 234, 244)
MUTED = (178, 188, 203)
BOMB = (104, 112, 250)
FRUIT = (142, 225, 145)
PATH = (90, 219, 255)


def draw_text(frame, text, point, *, color=LIGHT, size=0.48, thickness=1):
    cv2.putText(frame, text, point, FONT, size, color, thickness, cv2.LINE_AA)


def draw_replay(frame, boxes, timestamp, detections_per_second, path=None):
    banner = 68
    annotated = frame.copy()
    fruit_count = bomb_count = 0
    for item in boxes:
        hazard = canonical(item.label) in BOMB_LABELS
        bomb_count += int(hazard)
        fruit_count += int(not hazard)
        color = BOMB if hazard else FRUIT
        x1, y1, x2, y2 = map(round, item.rect)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f'{item.label} {item.confidence:.2f}'
        (wide, tall), _ = cv2.getTextSize(label, FONT, 0.43, 1)
        left = max(0, min(x1, frame.shape[1] - wide - 10))
        top = max(0, y1 - tall - 8)
        cv2.rectangle(annotated, (left, top), (left + wide + 9, top + tall + 8), (22, 25, 34), -1)
        draw_text(annotated, label, (left + 4, top + tall + 3), color=color, size=0.43)
    if path is not None:
        cv2.arrowedLine(annotated, path[0], path[1], PATH, 3, cv2.LINE_AA, tipLength=0.18)
    output = cv2.copyMakeBorder(annotated, banner, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 28, 39))
    cv2.line(output, (0, banner - 1), (frame.shape[1], banner - 1), (85, 92, 114), 1)
    draw_text(output, 'PLIX  /  YOLO11 DETECTION REPLAY', (18, 27), size=0.67, thickness=2)
    draw_text(output, 'User-recorded OBS footage  |  Original cuts and cursor are human input',
              (18, 50), color=MUTED)
    draw_text(output, f'{timestamp:05.1f}s    {fruit_count} fruit    {bomb_count} bomb',
              (653, 23), color=LIGHT, size=0.47)
    details = f'{detections_per_second:g} detections/s'
    if path is not None:
        details += '  |  Arrow = plan only'
    draw_text(output, details, (653, 45), color=PATH if path is not None else MUTED, size=0.42)
    return output


def planned_swipe(planner, boxes, timestamp, frame, *, temporal=False):
    active = []
    for item in boxes:
        name = canonical(item.label)
        if name in BOMB_LABELS:
            active.append(replace(item, label='bomb'))
        elif name in FRUIT_LABELS:
            active.append(item)
    tick = round(timestamp * 60)
    restrict = lambda start, end: avoids_controls(start, end, frame.shape)
    if temporal:
        path = planner.plan(active, tick, frame.shape, frame=frame, accept_path=restrict)
        if path is not None:
            planner.confirm_swipe(path, tick)
        return path
    return planner.plan(active, tick, frame.shape, accept_path=restrict)


def save_preview(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode('.png', frame)
    if not ok:
        raise OSError(f'Could not encode the representative frame: {path}')
    path.write_bytes(data.tobytes())


def replay(args):
    if args.video.resolve() in (args.output.resolve(), args.still.resolve()):
        raise ValueError('The output paths cannot overwrite the source recording.')
    if args.output.resolve() == args.still.resolve():
        raise ValueError('The video and still need separate output paths.')
    reader = cv2.VideoCapture(str(args.video.resolve()))
    recorder = Recorder(args.output.resolve(), fps=args.fps)
    bomb_confidence = BOMB_CONFIDENCE if args.temporal else .21
    planner = None
    if args.plans:
        planner = (ScreenSwipePlanner(fruit_confidence=args.confidence, bomb_confidence=bomb_confidence)
                   if args.temporal else SwipePlanner(fruit_confidence=args.confidence))
    best = None
    frames = samples = 0
    try:
        if not reader.isOpened():
            raise OSError(f'Could not open the source recording: {args.video}')
        fps = reader.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps < args.fps:
            raise ValueError(f'The source needs a readable frame rate of at least {args.fps} fps.')
        x, y, width, height = VIEWPORT
        if (reader.get(cv2.CAP_PROP_FRAME_WIDTH) < x + width
                or reader.get(cv2.CAP_PROP_FRAME_HEIGHT) < y + height):
            raise ValueError(f'The {VIEWPORT} viewport does not fit this recording.')
        duration = reader.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        start, end = math.ceil(args.start * fps), min(math.ceil(args.end * fps), round(duration * fps))
        count = math.ceil((end - start) * args.fps / fps)
        if count <= 0:
            raise ValueError('The selected interval is empty.')
        detector = Detector(args.weights.resolve(), args.device, args.imgsz, confidence=bomb_confidence)
        if not reader.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise OSError(f'Could not seek to frame {start} in {args.video}.')
        index = start
        for offset in range(0, count, args.detect_every):
            frame_index = start + int(offset * fps / args.fps)
            while index < frame_index:
                if not reader.grab():
                    raise OSError(f'Could not skip to source frame {frame_index}.')
                index += 1
            ok, image = reader.read()
            if not ok:
                raise OSError(f'Could not read source frame {frame_index}.')
            index += 1
            frame = cv2.resize(image[y:y + height, x:x + width], IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            boxes = [item for item in detector.detect(frame)
                     if canonical(item.label) in BOMB_LABELS or item.confidence >= args.confidence]
            timestamp = frame_index / fps
            path = planned_swipe(planner, boxes, timestamp, frame, temporal=args.temporal) if planner is not None else None
            annotated = draw_replay(frame, boxes, timestamp, args.fps / args.detect_every, path)
            # Show the exact recorded frame associated with each detection sample.
            repeat = min(args.detect_every, count - offset)
            for _ in range(repeat):
                recorder.write(annotated)
            frames += repeat
            samples += 1
            fruit = sum(canonical(item.label) not in BOMB_LABELS for item in boxes)
            bomb = len(boxes) - fruit
            special = any(canonical(item.label) == 'pomegranate' for item in boxes)
            score = (int(args.temporal and special), int(bool(fruit and bomb)), min(fruit, 4) + min(bomb, 2),
                     sum(item.confidence for item in boxes))
            if best is None or score > best[0]:
                best = score, annotated
            if samples % 100 == 0:
                print(f'{frames}/{count} output frames, source {timestamp:.1f}s', flush=True)
    finally:
        reader.release()
        recorder.close()
    if best is None:
        raise OSError('No replay frames were rendered.')
    save_preview(args.still.resolve(), best[1])
    print(f'{args.output} ({frames / args.fps:.2f}s at {args.fps} fps, {samples} detection samples).')
    print(f'Representative frame: {args.still}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', nargs='?', type=Path, default=DEFAULT_VIDEO)
    parser.add_argument('--weights', type=Path, default=ROOT / 'weights' / 'plix.pt')
    parser.add_argument('--output', type=Path, default=ROOT / 'deliverables' / 'plix_detection_replay.mp4')
    parser.add_argument('--still', type=Path, default=ROOT / 'deliverables' / 'plix_detection_preview.png')
    parser.add_argument('--start', type=float, default=6.7, help='Start time in source seconds')
    parser.add_argument('--end', type=float, default=69.9, help='Exclusive end time in source seconds')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--detect-every', type=int, default=3, help='Run YOLO every N output frames')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--confidence', type=float, default=FRUIT_CONFIDENCE, help='Fruit confidence threshold')
    parser.add_argument('--device')
    parser.add_argument('--plans', action='store_true', help='Display planned directions without mouse input')
    parser.add_argument('--temporal', action='store_true', help='Use the updated tracking and hazard policy')
    args = parser.parse_args()
    if not 0 <= args.start < args.end < float('inf'):
        parser.error('The interval must be finite with 0 <= start < end.')
    if not 1 <= args.fps <= 60 or args.detect_every < 1 or args.imgsz < 32:
        parser.error('FPS must be from 1 to 60, detection step positive and image size at least 32.')
    if not BOMB_CONFIDENCE <= args.confidence <= 1:
        parser.error(f'Fruit confidence must be between {BOMB_CONFIDENCE:g} and 1.')
    try:
        replay(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
