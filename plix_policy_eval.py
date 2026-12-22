"""Compare Plix swipe planners on the same recorded detections without applying input."""

import argparse
import csv
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import cv2

from autoplay import Detection, Detector, SwipePlanner
from prepare_plix_recordings import IMAGE_SIZE, VIEWPORT
from screen_autoplay import BOMB_CONFIDENCE, BOMB_LABELS, FRUIT_CONFIDENCE, FRUIT_LABELS, avoids_controls, canonical


TICKS_PER_SECOND = 60
LEGACY_BOMB_CONFIDENCE = 0.21
TRUE_VALUES = {'1', 'true', 'yes', 'verified', 'checked'}


def interval(value):
    try:
        start, end = (float(part) for part in value.split(':'))
        if 0 <= start < end < math.inf:
            return start, end
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('Expected an interval START:END in seconds, for example 131:152.')


def coordinates(value, count):
    try:
        values = tuple(int(part) for part in value.split(','))
        if len(values) == count and all(number >= 0 for number in values) and min(values[-2:]) >= 2:
            return values
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f'Expected {count} comma-separated pixel coordinates or sizes.')


def actionable(boxes):
    for item in boxes:
        name = canonical(item.label)
        if name in BOMB_LABELS:
            yield replace(item, label='bomb')
        elif name in FRUIT_LABELS:
            yield replace(item, label=name)


def yolo_boxes(path, names, size):
    width, height = size
    for number, row in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not row.strip():
            continue
        try:
            kind, x, y, w, h = row.split()
            label = names[int(kind)]
            x, y, w, h = map(float, (x, y, w, h))
            if int(kind) < 0 or not all(math.isfinite(v) for v in (x, y, w, h)) or min(w, h) <= 0:
                raise ValueError
        except (IndexError, ValueError) as exc:
            raise ValueError(f'Invalid YOLO box in {path}, line {number}.') from exc
        yield Detection(label, 1.0, ((x - w / 2) * width, (y - h / 2) * height,
                                    (x + w / 2) * width, (y + h / 2) * height))


def labeled_frames(dataset, video, source_fps, size, split, trust_empty):
    if dataset is None:
        return {}
    names = (dataset / 'classes.txt').read_text(encoding='utf-8-sig').splitlines()
    result = {}
    with (dataset / 'manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row.get('split') != split:
                continue
            source = row.get('video')
            if source and Path(source.replace('\\', '/')).name.casefold() != video.name.casefold():
                continue
            if row.get('frame'):
                index = int(row['frame'])
            elif row.get('time_s'):
                index = round(float(row['time_s']) * source_fps)
            else:
                raise ValueError('The label manifest needs a source frame or time_s column.')
            path = Path(row['image'])
            if path.parts[0] != 'images' or '..' in path.parts:
                raise ValueError(f'Invalid relative image path in the label manifest: {path}')
            label_file = (dataset / 'labels' / Path(*path.parts[1:])).with_suffix('.txt')
            if not label_file.is_file():
                raise FileNotFoundError(f'Missing annotation: {label_file}')
            explicit_empty = trust_empty or any((row.get(column) or '').casefold() in TRUE_VALUES
                                                for column in ('verified_empty', 'hard_negative'))
            annotated = tuple(yolo_boxes(label_file, names, size))
            if annotated or explicit_empty:
                boxes = tuple(actionable(annotated))
                result[index] = boxes
    return result


def selected_frames(start, stop, source_fps, sample_fps, labels):
    step = max(1, round(source_fps / sample_fps))
    frames = set(range(start, stop, step))
    frames.update(index for index in labels if start <= index < stop)
    return sorted(frames)


def read_frames(reader, indices, crop, size):
    x, y, width, height = crop
    if not indices:
        return
    previous = indices[0]
    if not reader.set(cv2.CAP_PROP_POS_FRAMES, previous):
        raise OSError(f'Could not seek to video frame {previous}.')
    for index in indices:
        while previous < index:
            if not reader.grab():
                raise OSError(f'Could not skip to video frame {index}.')
            previous += 1
        success, frame = reader.read()
        if not success:
            raise OSError(f'Could not read video frame {index}.')
        if x + width > frame.shape[1] or y + height > frame.shape[0]:
            raise ValueError(f'The crop {crop} does not fit video frame {index}.')
        previous += 1
        yield index, cv2.resize(frame[y:y + height, x:x + width], size, interpolation=cv2.INTER_AREA)


def intersects(path, box, margin=0):
    x1, y1, x2, y2 = box.rect
    left, top = math.floor(x1 - margin), math.floor(y1 - margin)
    width, height = math.ceil(x2 + margin) - left + 1, math.ceil(y2 + margin) - top + 1
    return cv2.clipLine((left, top, width, height), *path)[0]


@dataclass
class PolicyTotals:
    planned_swipes: int = 0
    paths_with_checked_frame: int = 0
    paths_on_checked_no_target_frames: int = 0
    paths_intersecting_annotated_bomb_box: int = 0
    paths_intersecting_annotated_bomb_margin: int = 0
    paths_intersecting_annotated_fruit_box: int = 0
    paths_intersecting_annotated_pomegranate_box: int = 0
    nearby_repeat_plans: int = 0


class PolicyReplay:
    def __init__(self, planner, totals, drag_ticks, bomb_margin, confidence, *, use_pixels=False):
        self.planner = planner
        self.totals = totals
        self.drag_ticks = drag_ticks
        self.bomb_margin = bomb_margin
        self.confidence = confidence
        self.use_pixels = use_pixels
        self.available_at = -1
        self.recent_plans = []

    def advance(self, detections, tick, frame, labels):
        shape = frame.shape
        eligible = [item for item in detections if item.confidence >= self.confidence]
        extras = {'frame': frame} if self.use_pixels else {}
        path = self.planner.plan(eligible, tick, shape, accept_path=lambda a, b: avoids_controls(a, b, shape),
                                 **extras)
        if path is None or tick < self.available_at:
            return
        self.available_at = tick + self.drag_ticks
        confirm = getattr(self.planner, 'confirm_swipe', None)
        if confirm is not None:
            confirm(path, tick)

        self.totals.planned_swipes += 1
        center = tuple((a + b) / 2 for a, b in zip(*path))
        self.recent_plans = [(old, point) for old, point in self.recent_plans if tick - old <= 12]
        if any(math.dist(center, point) <= 24 for _, point in self.recent_plans):
            self.totals.nearby_repeat_plans += 1
        self.recent_plans.append((tick, center))

        if labels is None:
            return
        self.totals.paths_with_checked_frame += 1
        self.totals.paths_on_checked_no_target_frames += int(not labels)
        self.totals.paths_intersecting_annotated_bomb_box += int(any(
            box.label == 'bomb' and intersects(path, box) for box in labels))
        self.totals.paths_intersecting_annotated_bomb_margin += int(any(
            box.label == 'bomb' and intersects(path, box, self.bomb_margin) for box in labels))
        self.totals.paths_intersecting_annotated_fruit_box += int(any(
            box.label != 'bomb' and intersects(path, box) for box in labels))
        self.totals.paths_intersecting_annotated_pomegranate_box += int(any(
            box.label == 'pomegranate' and intersects(path, box) for box in labels))


def compare(args):
    from screen_policy import ScreenSwipePlanner

    reader = cv2.VideoCapture(str(args.video.resolve()))
    totals = {name: PolicyTotals() for name in ('original', 'revised')}
    sampled = checked = no_target = checked_bomb = checked_pomegranate = 0
    report_intervals = []
    try:
        source_fps = reader.get(cv2.CAP_PROP_FPS)
        frame_count = round(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        if not reader.isOpened() or not 0 < source_fps < math.inf or frame_count < 1:
            raise OSError(f'Could not read video metadata: {args.video}')
        labels = labeled_frames(args.labels, args.video, source_fps, args.size, args.label_split, args.trust_empty)
        confidence = min(args.bomb_confidence, args.legacy_bomb_confidence)
        detector = Detector(args.weights.resolve(), args.device, args.imgsz, confidence=confidence)
        intervals = sorted(args.interval or [(0.0, frame_count / source_fps)])
        if any(previous_end > next_start for (_, previous_end), (next_start, _) in zip(intervals, intervals[1:])):
            raise ValueError('Replay intervals cannot overlap.')
        for start, end in intervals:
            first = math.ceil(start * source_fps - 1e-8)
            stop = min(math.ceil(end * source_fps - 1e-8), frame_count)
            indices = selected_frames(first, stop, source_fps, args.fps, labels)
            if not indices:
                raise ValueError(f'Interval {start:g}:{end:g} has no video frames.')

            drag_ticks = math.ceil(args.drag_ms * TICKS_PER_SECOND / 1000)
            original = SwipePlanner(fruit_confidence=args.fruit_confidence)
            revised = ScreenSwipePlanner(fruit_confidence=args.fruit_confidence, bomb_confidence=args.bomb_confidence)
            players = (
                PolicyReplay(original, totals['original'], drag_ticks, args.bomb_margin, args.legacy_bomb_confidence),
                PolicyReplay(revised, totals['revised'], drag_ticks, args.bomb_margin, args.bomb_confidence,
                             use_pixels=True),
            )
            for index, frame in read_frames(reader, indices, args.crop, args.size):
                sampled += 1
                truth = labels.get(index)
                if truth is not None:
                    checked += 1
                    no_target += int(not truth)
                    checked_bomb += int(any(box.label == 'bomb' for box in truth))
                    checked_pomegranate += int(any(box.label == 'pomegranate' for box in truth))
                tick = round(index * TICKS_PER_SECOND / source_fps)
                boxes = list(actionable(detector.detect(frame)))
                for player in players:
                    player.advance(boxes, tick, frame, truth)
            report_intervals.append([first / source_fps, stop / source_fps])
            print(f'Compared {len(indices)} frames from {first / source_fps:.2f}s to {stop / source_fps:.2f}s.',
                  flush=True)
    finally:
        reader.release()

    summary = {
        'method': 'Offline comparison on common YOLO detections. Paths were never executed in the game.',
        'interpretation': 'Geometric intersections use annotated objects visible on the same frame and are not hits. '
                          'Nearby repeats are planned centers within 24 pixels and 0.20 seconds.',
        'video': str(args.video.resolve()), 'weights': str(args.weights.resolve()),
        'labels': str(args.labels.resolve()) if args.labels else None,
        'intervals_seconds': report_intervals, 'sample_fps_requested': args.fps,
        'fruit_confidence': args.fruit_confidence, 'original_bomb_confidence': args.legacy_bomb_confidence,
        'revised_bomb_confidence': args.bomb_confidence,
        'estimated_drag_occupancy_ms': args.drag_ms, 'bomb_margin_px': args.bomb_margin,
        'crop': args.crop, 'size': args.size, 'sampled_frames': sampled,
        'annotation_coverage': {'checked_frames': checked, 'checked_no_target_frames': no_target,
                                'checked_frames_with_bombs': checked_bomb,
                                'checked_frames_with_pomegranate': checked_pomegranate},
        'policies': {key: vars(item) for key, item in totals.items()},
    }
    if args.output is not None:
        if args.output.resolve() in (args.video.resolve(), args.weights.resolve()):
            raise ValueError('The result file cannot overwrite the video or model.')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--weights', type=Path, default=Path(__file__).parent / 'weights' / 'plix.pt')
    parser.add_argument('--labels', type=Path, help='Optional YOLO dataset with a source-frame manifest')
    parser.add_argument('--label-split', default='test')
    parser.add_argument('--trust-empty', action='store_true', help='Treat empty files as checked negative examples')
    parser.add_argument('--interval', action='append', type=interval, help='Replay START:END seconds; repeat for more rounds')
    parser.add_argument('--crop', type=lambda value: coordinates(value, 4), default=VIEWPORT)
    parser.add_argument('--size', type=lambda value: coordinates(value, 2), default=IMAGE_SIZE)
    parser.add_argument('--fps', type=float, default=20)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device')
    parser.add_argument('--fruit-confidence', type=float, default=FRUIT_CONFIDENCE)
    parser.add_argument('--bomb-confidence', type=float, default=BOMB_CONFIDENCE)
    parser.add_argument('--legacy-bomb-confidence', type=float, default=LEGACY_BOMB_CONFIDENCE)
    parser.add_argument('--drag-ms', type=float, default=45)
    parser.add_argument('--bomb-margin', type=float, default=10)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 0 < args.fps <= 60 or args.imgsz < 32:
        parser.error('FPS must be in (0, 60] and image size at least 32.')
    if not (0 < args.bomb_confidence <= args.fruit_confidence <= 1
            and 0 < args.legacy_bomb_confidence <= args.fruit_confidence):
        parser.error('Expected 0 < bomb confidence <= fruit confidence <= 1.')
    if not 0 <= args.drag_ms < math.inf or not 0 <= args.bomb_margin < math.inf:
        parser.error('Drag occupancy and bomb margin must be nonnegative finite values.')
    try:
        compare(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
