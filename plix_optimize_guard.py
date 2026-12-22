"""Search Plix's final bomb-check settings on labeled screen frames, without mouse input."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from autoplay import Detection
from bomb_verifier import (BombPatchVerifier, DEFAULT_GUARD_PROFILE, DEFAULT_WEIGHTS, GuardProfile,
                           local_swipe_patches, swipe_corridor_patches)
from plix_policy_eval import intersects, yolo_boxes
from screen_autoplay import avoids_controls
from screen_policy import Track, _fruit_paths, safe_orientation
from train_bomb_verifier import _alpha_paste, _extract_cutout


ROOT = Path(__file__).resolve().parent
SIDES = (84, 104, 126)
THRESHOLDS = (.25, .35, .45, .55, .65, .75, .85, .92, .97)


@dataclass(frozen=True)
class RouteScore:
    dangerous: bool
    crowded: bool
    simulated: bool
    baseline: float
    extra: tuple


def routes(boxes, shape):
    candidates = []
    for box in boxes:
        if box.label == 'bomb':
            continue
        track = Track(box.label, box.rect, box.center, box.center, 0, 1.0, observations=2)
        x, y = box.center
        special = box.label == 'pomegranate' and min(box.size) >= shape[0] * .20
        candidates.append((track, x, y, special, ()))

    seen = set()
    for index, candidate in enumerate(candidates):
        for path, _ in _fruit_paths(candidate, candidates[index + 1:], 0):
            if safe_orientation(path, shape, (), None, None) is None or not avoids_controls(*path, shape):
                continue
            for direction in (path, path[::-1]):
                if direction not in seen:
                    seen.add(direction)
                    yield direction


def occlusion_scenes(scenes, seed):
    """Overlay labeled fruit on real bomb frames, and fruit on fruit for controls."""
    rng = Random(seed)
    cutouts = []
    for pixels, boxes in scenes:
        bombs = [box for box in boxes if box.label == 'bomb']
        for fruit in boxes:
            center = tuple(round(value) for value in fruit.center)
            if fruit.label != 'bomb' and not any(intersects((center, center), b, 65) for b in bombs):
                cutout = _extract_cutout(pixels, fruit.rect)
                if cutout is not None:
                    cutouts.append(cutout)
    if not cutouts:
        return

    for pixels, boxes in scenes:
        bombs = [box for box in boxes if box.label == 'bomb']
        anchors = bombs or [box for box in boxes if box.label != 'bomb'][:1]
        for anchor in anchors:
            ax, ay = anchor.center
            radius = max(anchor.size)
            for _ in range(4 if bombs else 1):
                angle = rng.uniform(0, math.tau)
                distance = radius * rng.uniform(.36, .68)
                cx, cy = ax + math.cos(angle) * distance, ay + math.sin(angle) * distance
                sprite, mask = rng.choice(cutouts)
                scale = radius * rng.uniform(.90, 1.20) / max(sprite.shape[:2])
                fw, fh = sprite.shape[1] * scale, sprite.shape[0] * scale
                synthetic_fruit = Detection('fruit', 1.0, (cx - fw / 2, cy - fh / 2, cx + fw / 2, cy + fh / 2))
                canvas = pixels.copy()
                _alpha_paste(canvas, sprite, mask, cx, cy, scale=scale, angle=rng.uniform(-24, 24))
                # Only paths aiming at the overlaid fruit are considered in this stress case.
                yield canvas, (*bombs, synthetic_fruit)


def score_split(dataset, split, verifier, sides, rounds):
    names = (dataset / 'classes.txt').read_text(encoding='utf-8-sig').splitlines()
    scores, patches, groups = [], [], []
    scenes = []

    def flush():
        probs = verifier.predict_probs(patches)
        for dangerous, crowded, simulated, boundaries in groups:
            maxima = [max(probs[a:b]) for a, b in zip(boundaries, boundaries[1:])]
            scores.append(RouteScore(dangerous, crowded, simulated, maxima[0], tuple(maxima[1:])))
        groups.clear()
        patches.clear()

    def score_scene(pixels, boxes, simulated):
        bombs = [box for box in boxes if box.label == 'bomb']
        for path in routes(boxes, pixels.shape):
            dangerous = any(intersects(path, bomb) for bomb in bombs)
            if not dangerous and any(intersects(path, bomb, 8) for bomb in bombs):
                continue  # The narrow band around a bomb box is ambiguous.
            crowded = any(intersects(path, bomb, 80) for bomb in bombs)
            boundaries = [len(patches)]
            patches.extend(swipe_corridor_patches(pixels, path))
            boundaries.append(len(patches))
            for side in sides:
                patches.extend(local_swipe_patches(pixels, path, side))
                boundaries.append(len(patches))
            groups.append((dangerous, crowded, simulated, boundaries))
            if len(patches) >= 240:
                flush()

    images = sorted((dataset / 'images' / split).glob('*'))
    for image in images:
        if image.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
            continue
        pixels = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ValueError(f'Could not read {image}')
        height, width = pixels.shape[:2]
        labels = (dataset / 'labels' / split / image.name).with_suffix('.txt')
        boxes = tuple(yolo_boxes(labels, names, (width, height)))
        scenes.append((pixels, boxes))
        score_scene(pixels, boxes, False)
    seed = 1181 if split == 'val' else 7313
    for index in range(rounds):
        for pixels, boxes in occlusion_scenes(scenes, seed + index * 104729):
            score_scene(pixels, boxes, True)
        print(f'{split} 遮挡回合 {index + 1}/{rounds} 完成。', flush=True)
    if patches:
        flush()
    if not any(r.dangerous for r in scores) or not any(not r.dangerous for r in scores):
        raise ValueError(f'{split} needs both risky and safe annotated routes.')
    return len(scenes), scores


def evaluate(scores, baseline_threshold, profile=None):
    local_index = SIDES.index(profile.side) if profile else None
    counts = {'risky_total': 0, 'risky_passed': 0, 'safe_total': 0, 'safe_passed': 0,
              'crowded_safe_total': 0, 'crowded_safe_passed': 0, 'real_risky_total': 0, 'real_risky_passed': 0,
              'real_safe_total': 0, 'real_safe_passed': 0, 'stress_risky_total': 0, 'stress_risky_passed': 0}
    for score in scores:
        allowed = score.baseline < baseline_threshold and (
            profile is None or score.extra[local_index] < profile.threshold)
        prefix = 'risky' if score.dangerous else 'safe'
        counts[f'{prefix}_total'] += 1
        counts[f'{prefix}_passed'] += allowed
        separate = f'real_{prefix}' if not score.simulated else 'stress_risky' if score.dangerous else None
        if separate:
            counts[f'{separate}_total'] += 1
            counts[f'{separate}_passed'] += allowed
        if not score.dangerous and score.crowded:
            counts['crowded_safe_total'] += 1
            counts['crowded_safe_passed'] += allowed
    return counts


def meets_limits(result, baseline, max_loss):
    return all(baseline[f'{prefix}_passed'] - result[f'{prefix}_passed']
               <= math.floor(baseline[f'{prefix}_total'] * max_loss)
               for prefix in ('safe', 'real_safe', 'crowded_safe'))


def save_profile(destination, weights, profile):
    data = {'weights_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(), 'profile': asdict(profile)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix='.json', mode='w', encoding='utf-8', delete=False) as output:
        path = Path(output.name)
        json.dump(data, output, indent=2)
        output.write('\n')
    try:
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)


def optimize(args):
    cv2.setNumThreads(2)
    verifier = BombPatchVerifier(args.weights, args.device)
    threshold = verifier.guard_threshold
    incumbent = GuardProfile.load(args.profile, args.weights) if args.profile.is_file() else None
    if incumbent is not None and incumbent.side not in SIDES:
        raise ValueError('The installed profile uses a patch size outside this search. Use a separate --profile path.')
    print('正在批量比较带标注的安全路线与穿弹路线…', flush=True)
    val_images, val = score_split(args.dataset, 'val', verifier, SIDES, args.rounds)
    baseline = evaluate(val, threshold)
    current = evaluate(val, threshold, incumbent)
    candidates = []
    trials = []
    for side in SIDES:
        for cutoff in THRESHOLDS:
            profile = GuardProfile(side, cutoff)
            counts = evaluate(val, threshold, profile)
            valid = meets_limits(counts, baseline, args.max_safe_loss)
            trials.append({'profile': asdict(profile), 'limits_met': valid, 'counts': counts})
            if counts['risky_passed'] < current['risky_passed'] and valid and meets_limits(counts, current, args.max_safe_loss):
                candidates.append((profile, counts))
    candidates.sort(key=lambda pair: (pair[1]['risky_passed'], -pair[1]['crowded_safe_passed'],
                                      -pair[1]['safe_passed'], -pair[0].side, -pair[0].threshold))

    # Select on validation only. The test split is a final check of the selected profile.
    profile, selected = candidates[0] if candidates else (incumbent, current)
    test_images, test = score_split(args.dataset, 'test', verifier, SIDES, args.rounds)
    test_baseline = evaluate(test, threshold)
    test_incumbent = evaluate(test, threshold, incumbent)
    test_selected = evaluate(test, threshold, profile)
    accepted = (profile is not None and profile != incumbent
                and test_selected['risky_passed'] < test_incumbent['risky_passed']
                and meets_limits(test_selected, test_baseline, args.max_safe_loss)
                and meets_limits(test_selected, test_incumbent, args.max_safe_loss))
    if accepted and args.publish:
        save_profile(args.profile, args.weights, profile)
    report = {
        'method': 'CNN guard decisions on candidate swipes through annotated screenshots and seeded fruit-over-bomb '
                  'stress cases. Routes crossing a bomb box are marked risky. This does not measure in-game hits, '
                  'moving bombs, or upstream vetoes.',
        'trials': len(SIDES) * len(THRESHOLDS),
        'occlusion_rounds_per_split': args.rounds,
        'max_safe_loss': args.max_safe_loss,
        'baseline_threshold': threshold,
        'validation': {'images': val_images, 'baseline': baseline, 'incumbent': current, 'selected': selected},
        'test': {'images': test_images, 'baseline': test_baseline, 'incumbent': test_incumbent,
                 'selected': test_selected},
        'previous_profile': asdict(incumbent) if incumbent else None,
        'selected_profile': asdict(profile) if profile else None,
        'accepted': accepted,
        'published': accepted and args.publish,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({**report, 'validation_trials': trials}, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'plix_dataset_v2')
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--device')
    parser.add_argument('--rounds', type=int, default=3, help='Occlusion rounds per split')
    parser.add_argument('--max-safe-loss', type=float, default=.03)
    parser.add_argument('--report', type=Path, default=ROOT / 'results' / 'plix_bomb_guard_optimization.json')
    parser.add_argument('--profile', type=Path, default=DEFAULT_GUARD_PROFILE)
    parser.add_argument('--publish', action='store_true', help='Activate a profile only if the held-out checks pass')
    args = parser.parse_args()
    if not 0 <= args.max_safe_loss <= .10:
        parser.error('--max-safe-loss must be between 0 and .10')
    if not 1 <= args.rounds <= 20:
        parser.error('--rounds must be between 1 and 20')
    outputs = (args.report.resolve(), args.profile.resolve())
    if outputs[0] == outputs[1] or args.weights.resolve() in outputs:
        parser.error('Use separate paths for verifier weights, report, and profile')
    optimize(args)


if __name__ == '__main__':
    main()
