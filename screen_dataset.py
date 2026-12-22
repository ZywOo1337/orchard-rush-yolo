"""Prepare round-separated YOLO data from calibrated gameplay screenshots."""

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parent
DEFAULT_CLASSES = (
    'apple', 'banana', 'coconut', 'kiwi', 'lemon', 'mango', 'orange',
    'pear', 'peach', 'pineapple', 'plum', 'strawberry', 'watermelon', 'bomb',
)
SPLIT_WEIGHTS = {'train': 7, 'val': 2, 'test': 1}
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}


def split_counts(total):
    if total < len(SPLIT_WEIGHTS):
        raise ValueError('Capture at least three different rounds with unique frames.')
    targets = {split: weight * total / 10 for split, weight in SPLIT_WEIGHTS.items()}
    counts = {split: max(1, int(target)) for split, target in targets.items()}
    while sum(counts.values()) < total:
        split = max(counts, key=lambda key: targets[key] - counts[key])
        counts[split] += 1
    while sum(counts.values()) > total:
        split = max((key for key in counts if counts[key] > 1),
                    key=lambda key: counts[key] - targets[key])
        counts[split] -= 1
    return counts


def discover_rounds(captures):
    rounds = []
    seen = set()
    duplicates = 0
    for folder in sorted(path for path in captures.iterdir() if path.is_dir()):
        items = []
        for path in sorted(folder.glob('frame_*')):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            digest = hashlib.sha256(path.read_bytes()).digest()
            if digest in seen:
                duplicates += 1
                continue
            with Image.open(path) as image:
                width, height = image.size
                image.verify()
            seen.add(digest)
            items.append((path, width, height))
        if items:
            rounds.append((folder.name, items))
    return rounds, duplicates


def prepare(captures, output, classes, seed):
    captures, output = captures.resolve(), output.resolve()
    if not captures.is_dir():
        raise FileNotFoundError(f'Capture directory not found: {captures}')
    if output == captures or captures in output.parents or output in captures.parents:
        raise ValueError('Keep the dataset directory separate from the original captures.')
    if output.exists():
        raise FileExistsError(f'Choose a new dataset directory: {output}')
    rounds, duplicates = discover_rounds(captures)
    round_counts = split_counts(len(rounds))
    random.Random(seed).shuffle(rounds)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.screen-dataset-', dir=output.parent) as temporary:
        staging = Path(temporary) / 'dataset'
        rows, image_counts = [], Counter()
        offset = 0
        for split, count in round_counts.items():
            images = staging / 'images' / split
            labels = staging / 'labels' / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for number, (name, items) in enumerate(rounds[offset:offset + count], start=offset + 1):
                for index, (capture, width, height) in enumerate(items, start=1):
                    stem = f'round_{number:03d}_frame_{index:05d}'
                    image_path = images / (stem + capture.suffix.lower())
                    shutil.copy2(capture, image_path)
                    (labels / (stem + '.txt')).write_text('', encoding='ascii')
                    rows.append({'image': image_path.relative_to(staging).as_posix(), 'split': split,
                                 'round': name, 'width': width, 'height': height, 'objects': 0})
                    image_counts[split] += 1
            offset += count
        with (staging / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        config = {split: f'images/{split}' for split in round_counts}
        config['names'] = dict(enumerate(classes))
        (staging / 'data.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                                           encoding='utf-8')
        (staging / 'classes.txt').write_text(''.join(name + '\n' for name in classes), encoding='utf-8')
        meta = {'annotation_source': 'unannotated Windows gameplay screenshots; awaiting manual YOLO labels',
                'manually_confirmed_images': 0, 'round_counts': round_counts,
                'image_counts': dict(image_counts), 'exact_duplicate_files_discarded': duplicates,
                'group_split_seed': seed}
        (staging / 'collection.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
        staging.rename(output)
    print(f'Prepared {len(rows)} images across {len(rounds)} rounds ({duplicates} exact duplicates removed).')
    for split in round_counts:
        print(f'{split}: {round_counts[split]} rounds, {image_counts[split]} images')
    print('Label the images manually before training.')


def parse_classes(value):
    classes = [item.strip() for item in value.split(',')]
    if not 1 <= len(classes) <= 16 or not all(classes) or len(set(classes)) != len(classes):
        raise argparse.ArgumentTypeError('Provide one to sixteen distinct comma-separated class names.')
    return classes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures', type=Path, default=ROOT / 'screen_captures')
    parser.add_argument('--output', type=Path, default=ROOT / 'screen_dataset')
    parser.add_argument('--classes', type=parse_classes, default=DEFAULT_CLASSES,
                        help='Comma-separated class names ordered by YOLO class ID.')
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    prepare(args.captures, args.output, args.classes, args.seed)
