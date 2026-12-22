"""Estimate relative Plix swipe coverage against visible trajectories in OBS footage."""

import argparse
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import statistics
import sys

import cv2

from autoplay import Detection, Detector
from plix_policy_eval import (actionable, coordinates, intersects, interval, labeled_frames,
                              read_frames, selected_frames)
from prepare_plix_recordings import IMAGE_SIZE, VIEWPORT
from screen_autoplay import avoids_controls


FPS = 60
ROOT = Path(__file__).resolve().parent
MODEL_FLOOR = .15


@dataclass
class VisualTrack:
    frames: list[int] = field(default_factory=list)
    boxes: list[Detection] = field(default_factory=list)
    supports_annotation: bool = False
    first_usable: int | None = None

    def accept(self, tick, item, annotations, shape):
        if self.frames and self.frames[-1] == tick:
            self.boxes[-1] = item
        else:
            self.frames.append(tick)
            self.boxes.append(item)
        self.supports_annotation |= any(box.label != 'bomb' and iou(item.rect, box.rect) >= .35
                                        for box in annotations)
        x, y = item.center
        height, width = shape[:2]
        if (self.first_usable is None and 9 <= x < width - 9
                and .09 * height <= y < height - 5):
            self.first_usable = tick

    def qualified(self):
        return (self.first_usable is not None and len(self.boxes) >= 3
                and max(math.dist(box.center, self.boxes[0].center) for box in self.boxes) >= 12)

    def pose(self, tick):
        i = bisect_right(self.frames, tick)
        if not 0 < i < len(self.frames):
            return self.boxes[i - 1].rect if i and tick - self.frames[i - 1] < 1 else None
        left, right = self.frames[i - 1], self.frames[i]
        if right - left > 8:
            return None
        fraction = (tick - left) / (right - left)
        return tuple(a + fraction * (b - a) for a, b in zip(self.boxes[i - 1].rect, self.boxes[i].rect))


def iou(a, b):
    common = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return common / max(1, area - common)


def match_tracks(active, boxes, tick, annotations, shape):
    active[:] = [track for track in active if tick - track.frames[-1] <= 8]
    matches = []
    for i, track in enumerate(active):
        previous = track.boxes[-1]
        x, y = previous.center
        dt = tick - track.frames[-1]
        dx = dy = 0
        if len(track.boxes) > 1:
            older = track.boxes[-2].center
            span = track.frames[-1] - track.frames[-2]
            dx, dy = (x - older[0]) * dt / span, (y - older[1]) * dt / span
        for j, box in enumerate(boxes):
            if (box.label == 'pomegranate') != (previous.label == 'pomegranate'):
                continue
            bw, bh = box.size
            pw, ph = previous.size
            scale = abs(math.log((bw * bh) / (pw * ph)))
            distance = math.dist(box.center, (x + dx, y + dy))
            limit = max(16, min(65, .43 * max(bw, bh, pw, ph) + 3.5 * dt))
            if distance < limit and scale < 1.2:
                mismatch = 0 if box.label == previous.label else .2
                matches.append((distance / limit + .25 * scale + mismatch, i, j))
    used_tracks, used_boxes = set(), set()
    for _, i, j in sorted(matches):
        if i in used_tracks or j in used_boxes:
            continue
        active[i].accept(tick, boxes[j], annotations, shape)
        used_tracks.add(i)
        used_boxes.add(j)
    new_tracks = []
    for j, box in enumerate(boxes):
        if j not in used_boxes:
            track = VisualTrack()
            track.accept(tick, box, annotations, shape)
            active.append(track)
            new_tracks.append(track)
    return new_tracks


@dataclass(frozen=True)
class PlannedSwipe:
    tick: int
    begin: float
    end: float
    path: tuple

    def contacts(self, track):
        for i in range(13):
            progress = i / 12
            t = self.begin + progress * (self.end - self.begin)
            rect = track.pose(t)
            if rect is None:
                continue
            x1, y1, x2, y2 = rect
            a, b = self.path
            x, y = (a[k] + progress * (b[k] - a[k]) for k in range(2))
            dx, dy = x - (x1 + x2) / 2, y - (y1 + y2) / 2
            if math.hypot(dx / max(4, .41 * (x2 - x1)), dy / max(4, .41 * (y2 - y1))) <= 1:
                return t
        return None


class Simulation:
    def __init__(self, planner, source_fps, observation_fps, inference_ms, drag_ms, pre_swipe_ms=0):
        self.planner = planner
        self.sample_spacing = source_fps / observation_fps
        self.inference_ticks = inference_ms * FPS / 1000
        self.pre_swipe_ticks = pre_swipe_ms * FPS / 1000
        self.drag_ticks = drag_ms * FPS / 1000
        parameters = inspect.signature(planner.plan).parameters
        self.lead_supported = 'lead_ticks' in parameters
        self.cursor_supported = 'cursor' in parameters
        self.cursor = None
        self.next_frame = None
        self.swipes = []
        self.stats = Counter(planner_frames=0, annotated_frame_paths=0, checked_empty_frame_paths=0,
                             annotated_bomb_box_paths=0, annotated_bomb_margin_paths=0,
                             model_bomb_box_paths=0, model_bomb_approach_paths=0,
                             annotated_bomb_approach_paths=0, recovered_swipes=0)

    def advance(self, index, tick, boxes, frame, truth, source_fps):
        if self.next_frame is not None and index + .500001 < self.next_frame:
            return
        # Match the scheduled sample to the nearest decoded frame without forcing 48 Hz
        # to round down to 30 Hz on a 60 fps recording.
        scheduled = index if self.next_frame is None else max(index - .5, self.next_frame)
        capture_age = max(0, scheduled - index) * FPS / source_fps
        self.next_frame = scheduled + max(self.sample_spacing, self.inference_ticks * source_fps / FPS)
        self.stats['planner_frames'] += 1
        shape = frame.shape
        if self.cursor is None:
            self.cursor = (shape[1] // 2, round(shape[0] * .80))
        options = {'frame': frame, 'accept_path': lambda a, b: avoids_controls(a, b, shape)}
        if self.lead_supported:
            options['lead_ticks'] = capture_age + self.inference_ticks + self.pre_swipe_ticks + self.drag_ticks / 2
        if self.cursor_supported:
            options['cursor'] = self.cursor
        path = self.planner.plan(boxes, tick, shape, **options)
        if path is None:
            return
        self.stats['recovered_swipes'] += int(getattr(self.planner, 'used_recovery', False))
        self.planner.confirm_swipe(path, tick)
        drag_begin = tick + capture_age + self.inference_ticks + self.pre_swipe_ticks
        drag_end = drag_begin + self.drag_ticks
        # The runtime blocks capture during the drag. Both simulations share the decoded frames.
        self.next_frame = max(self.next_frame, index + (drag_end - tick) * source_fps / FPS)
        self.swipes.append(PlannedSwipe(tick, drag_begin, drag_end, path))
        approach = (self.cursor, path[0])
        self.cursor = path[1]
        self.stats['model_bomb_box_paths'] += int(any(
            box.label == 'bomb' and box.confidence >= .15 and intersects(path, box) for box in boxes))
        self.stats['model_bomb_approach_paths'] += int(any(
            box.label == 'bomb' and box.confidence >= .15 and intersects(approach, box) for box in boxes))
        if truth is not None:
            self.stats['annotated_frame_paths'] += 1
            self.stats['checked_empty_frame_paths'] += int(not truth)
            hazards = [box for box in truth if box.label == 'bomb']
            self.stats['annotated_bomb_box_paths'] += int(any(intersects(path, box) for box in hazards))
            self.stats['annotated_bomb_margin_paths'] += int(any(intersects(path, box, 10) for box in hazards))
            self.stats['annotated_bomb_approach_paths'] += int(any(intersects(approach, box) for box in hazards))


def summarize(tracks, sim, bomb_tracks=()):
    qualified = [track for track in tracks if track.qualified()]
    first_contacts = {}
    contacts_per_swipe = Counter()
    for swipe in sim.swipes:
        hit = []
        for i, track in enumerate(qualified):
            if swipe.end < track.first_usable or swipe.begin >= track.frames[-1] + 1:
                continue
            time = swipe.contacts(track)
            if time is not None and time >= track.first_usable:
                first_contacts.setdefault(i, (time - track.first_usable) * 1000 / FPS)
                hit.append(i)
        contacts_per_swipe[len(hit)] += 1
    linked = {i for i, track in enumerate(qualified) if track.supports_annotation}
    return {
        **dict(sim.stats), 'planned_swipes': len(sim.swipes),
        'trajectory_count': len(qualified), 'covered_trajectories': len(first_contacts),
        'annotation_linked_trajectories': len(linked),
        'covered_annotation_linked_trajectories': len(linked & first_contacts.keys()),
        'median_first_contact_ms': round(statistics.median(first_contacts.values()), 1) if first_contacts else None,
        'paths_with_no_qualified_trajectory_contact': contacts_per_swipe[0],
        'paths_with_multiple_trajectory_contacts': sum(n for k, n in contacts_per_swipe.items() if k >= 2),
        'paths_contacting_interpolated_bomb_cores': sum(any(
            swipe.contacts(bomb) is not None for bomb in bomb_tracks if len(bomb.frames) >= 2
        ) for swipe in sim.swipes),
    }, first_contacts


def uncovered_tracks(tracks, contacts, predictions, source_fps):
    misses = []
    for i, track in enumerate(track for track in tracks if track.qualified()):
        if i in contacts:
            continue
        observed = 0
        near_bombs = 0
        for tick, box in zip(track.frames, track.boxes):
            frame = round(tick * source_fps / FPS)
            detected = predictions.frames.get(str(frame), ())
            observed += int(any(label != 'bomb' and confidence >= .20 and iou(rect, box.rect) >= .35
                                for label, confidence, rect in detected))
            near_bombs += int(any(label == 'bomb' and math.dist(
                ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2), box.center) < 105
                for label, _, rect in detected))
        misses.append({
            'label': Counter(box.label for box in track.boxes).most_common(1)[0][0],
            'time_s': [round(track.frames[0] / FPS, 3), round(track.frames[-1] / FPS, 3)],
            'first_center': [round(v) for v in track.boxes[0].center],
            'last_center': [round(v) for v in track.boxes[-1].center],
            'prior_size_observations': len(track.frames), 'updated_size_overlapping_detections': observed,
            'observations_near_updated_model_bomb': near_bombs,
        })
    return misses


def saved_module(path):
    name = 'plix_speed_baseline'
    registration = importlib.util.spec_from_file_location(name, path)
    if registration is None or registration.loader is None:
        raise ImportError(f'Cannot load saved baseline: {path}')
    result = importlib.util.module_from_spec(registration)
    sys.modules[name] = result
    registration.loader.exec_module(result)
    return result


class ReplayPredictions:
    def __init__(self, meta, path, weights, device):
        self.meta = meta
        self.path = path
        self.frames = {}
        if path and path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved.get('meta') != meta:
                raise ValueError('Cached predictions belong to a different replay interval or checkpoint.')
            self.frames = saved['frames']
        self.detector = None if self.frames else Detector(
            weights.resolve(), device, meta['imgsz'], confidence=MODEL_FLOOR)

    def boxes(self, index, frame):
        if self.detector is None:
            return tuple(Detection(name, confidence, tuple(rect))
                         for name, confidence, rect in self.frames[str(index)])
        boxes = tuple(actionable(self.detector.detect(frame)))
        self.frames[str(index)] = [(box.label, box.confidence, box.rect) for box in boxes]
        return boxes

    def save(self):
        if self.path and self.detector is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({'meta': self.meta, 'frames': self.frames}, separators=(',', ':')),
                                 encoding='utf-8')


def run(args):
    import screen_policy

    source_files = {path.resolve() for path in (args.baseline, args.video, args.weights)}
    output_files = [path.resolve() for path in (args.cache, args.updated_cache, args.output) if path is not None]
    for path in output_files:
        if path in source_files:
            raise ValueError('The output or cache cannot overwrite an input file.')
    if len(set(output_files)) != len(output_files):
        raise ValueError('Use separate paths for the output report and detection caches.')
    old = saved_module(args.baseline)
    updated_digest = hashlib.sha256(Path(screen_policy.__file__).read_bytes()).hexdigest()
    reader = cv2.VideoCapture(str(args.video.resolve()))
    try:
        source_fps = reader.get(cv2.CAP_PROP_FPS)
        if not reader.isOpened() or not 0 < source_fps < math.inf:
            raise OSError(f'Cannot read video: {args.video}')
        stop = min(round(reader.get(cv2.CAP_PROP_FRAME_COUNT)), math.ceil(args.interval[1] * source_fps))
        start = math.ceil(args.interval[0] * source_fps)
        truth = labeled_frames(args.labels, args.video, source_fps, args.size, 'test', True)
        indices = selected_frames(start, stop, source_fps, args.fps, truth)
        if not indices or len(indices) < 3:
            raise ValueError('Pick a replay interval with at least three sampled frames.')
        meta = {'video': str(args.video.resolve()), 'video_mtime': args.video.stat().st_mtime_ns,
                'weights_sha256': hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                'imgsz': args.imgsz, 'crop': list(args.crop), 'size': list(args.size), 'indices': indices}
        previous_predictions = ReplayPredictions(meta, args.cache, args.weights, args.device)
        updated_predictions = previous_predictions
        updated_imgsz = args.updated_imgsz or args.imgsz
        if updated_imgsz != args.imgsz:
            updated_predictions = ReplayPredictions(dict(meta, imgsz=updated_imgsz), args.updated_cache,
                                                     args.weights, args.device)
        sims = {
            'previous': Simulation(old.ScreenSwipePlanner(), source_fps, args.previous_fps,
                                   args.previous_inference_ms, args.previous_drag_ms),
            'updated': Simulation(screen_policy.ScreenSwipePlanner(), source_fps, args.updated_fps,
                                  args.updated_inference_ms, args.updated_drag_ms, args.updated_pre_swipe_ms),
        }
        active, tracks, active_bombs, bomb_tracks = [], [], [], []
        for index, frame in read_frames(reader, indices, args.crop, args.size):
            boxes = previous_predictions.boxes(index, frame)
            tick = round(index * FPS / source_fps)
            checked = truth.get(index)
            usable = [box for box in boxes if box.label not in ('bomb', 'pomegranate')
                      and box.confidence >= args.reference_confidence and min(box.size) >= 18]
            tracks.extend(match_tracks(active, usable, tick, checked or (), frame.shape))
            hazards = [box for box in boxes if box.label == 'bomb' and min(box.size) >= 18]
            bomb_tracks.extend(match_tracks(active_bombs, hazards, tick, (), frame.shape))
            updated_boxes = boxes if updated_predictions is previous_predictions else updated_predictions.boxes(index, frame)
            if args.fruit_dropout_every and tick % args.fruit_dropout_every < 3:
                boxes = [box for box in boxes if box.label == 'bomb']
                updated_boxes = [box for box in updated_boxes if box.label == 'bomb']
            sims['previous'].advance(index, tick, boxes, frame, checked, source_fps)
            sims['updated'].advance(index, tick, updated_boxes, frame, checked, source_fps)
        previous_predictions.save()
        if updated_predictions is not previous_predictions:
            updated_predictions.save()
    finally:
        reader.release()
    results, delays = {}, {}
    for key, sim in sims.items():
        results[key], delays[key] = summarize(tracks, sim, bomb_tracks)
    comparable = delays['previous'].keys() & delays['updated'].keys()
    paired = {key: round(statistics.median(row[i] for i in comparable), 1) if comparable else None
              for key, row in delays.items()}
    same_detections = updated_predictions is previous_predictions
    report = {
        'method': ('OBS replay with common YOLO detections and modeled serial inference and drag time.'
                   if same_detections else 'OBS replay with each configuration\'s YOLO size, a fixed '
                   'previous-size reference, and modeled serial inference and drag time.'),
        'limitation': 'Contacts are geometric proxies against interpolated detector trajectories, not game hits. '
                      'The recording contains human slices and never reacts to simulated paths. The fresh-screen '
                      'bomb check is represented by its timing cost only.',
        'weights': str(args.weights.resolve()), 'reader_frames': len(indices),
        'baseline_sha256': hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        'updated_policy_sha256': updated_digest,
        'inference_image_sizes': {'previous': args.imgsz, 'updated': updated_imgsz, 'reference': args.imgsz},
        'interval_seconds': list(args.interval), 'reference_confidence': args.reference_confidence,
        'fruit_dropout_every_ticks': args.fruit_dropout_every or None,
        'fruit_dropout_duration_ticks': 3 if args.fruit_dropout_every else None,
        'annotated_frames_in_interval': sum(index in truth for index in indices),
        'timing_assumptions_ms': {
            'previous': {'capture_to_start': args.previous_inference_ms, 'drag': args.previous_drag_ms,
                         'capture_rate_limit_hz': args.previous_fps},
            'updated': {'capture_to_start': args.updated_inference_ms, 'drag': args.updated_drag_ms,
                        'additional_pre_swipe_check': args.updated_pre_swipe_ms,
                        'capture_rate_limit_hz': args.updated_fps},
        },
        'paired_trajectory_count': len(comparable), 'paired_median_first_contact_ms': paired,
        'covered_only_by_previous': len(delays['previous'].keys() - comparable),
        'covered_only_by_updated': len(delays['updated'].keys() - comparable),
        'updated_uncovered_trajectories': uncovered_tracks(tracks, delays['updated'], updated_predictions, source_fps),
        'results': results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--baseline', type=Path,
                        default=ROOT / 'results' / 'plix_screen_policy_v2_baseline.py')
    parser.add_argument('--weights', type=Path, default=ROOT / 'weights' / 'plix_v2.pt')
    parser.add_argument('--imgsz', type=int, default=512)
    parser.add_argument('--updated-imgsz', type=int, help='Run the updated policy at a different YOLO input size')
    parser.add_argument('--device')
    parser.add_argument('--interval', type=interval, default=(131, 152))
    parser.add_argument('--crop', type=lambda value: coordinates(value, 4), default=VIEWPORT)
    parser.add_argument('--size', type=lambda value: coordinates(value, 2), default=IMAGE_SIZE)
    parser.add_argument('--fps', type=float, default=60, help='Common decoded observation rate')
    parser.add_argument('--previous-fps', type=float, default=30)
    parser.add_argument('--updated-fps', type=float, default=60)
    parser.add_argument('--previous-inference-ms', type=float, default=55)
    parser.add_argument('--updated-inference-ms', type=float, default=42)
    parser.add_argument('--updated-pre-swipe-ms', type=float, default=0,
                        help='Extra time to validate the path, paid only when a swipe is planned')
    parser.add_argument('--previous-drag-ms', type=float, default=45)
    parser.add_argument('--updated-drag-ms', type=float, default=24)
    parser.add_argument('--reference-confidence', type=float, default=.24)
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--updated-cache', type=Path)
    parser.add_argument('--fruit-dropout-every', type=int, default=0, metavar='TICKS',
                        help='Hide fruit detections from both policies for 3 ticks at the start of each period')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    rates = (args.previous_fps, args.updated_fps, args.fps)
    times = (args.previous_inference_ms, args.updated_inference_ms, args.updated_pre_swipe_ms,
             args.previous_drag_ms, args.updated_drag_ms)
    if not all(0 < rate <= 60 for rate in rates) or not all(0 <= t < math.inf for t in times):
        parser.error('Rates must be in (0, 60] and timings must be finite nonnegative values.')
    if (args.imgsz < 32 or (args.updated_imgsz is not None and args.updated_imgsz < 32)
            or not MODEL_FLOOR <= args.reference_confidence <= 1):
        parser.error('Use an image size of at least 32 and a reference confidence from .15 to 1.')
    if args.fruit_dropout_every and args.fruit_dropout_every < 6:
        parser.error('--fruit-dropout-every must be zero or at least six ticks')
    try:
        run(args)
    except (OSError, ImportError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
