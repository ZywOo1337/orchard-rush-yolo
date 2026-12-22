"""Assemble the visual decisions and reversibly stage them for LabelImg."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
import yaml

from labelimg_bridge import export_workspace


LABELS = ('banana', 'coconut', 'greenapple', 'kiwi', 'lemon', 'mango', 'orange',
          'peach', 'pineapple', 'watermelon', 'bomb')
SIDES = ('left', 'top', 'right', 'bottom')
SPLITS = {'train': 252, 'val': 72, 'test': 36}
DECISIONS = {544: 'lemon', 547: 'lemon', 554: 'kiwi', 588: 'kiwi', 589: 'kiwi'}


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def iou(a, b):
    _, x1, y1, x2, y2 = a
    _, u1, v1, u2, v2 = b
    common = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    area = (x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1)
    return common / max(1, area - common)


def add_box(boxes, box):
    for index, existing in enumerate(boxes):
        if iou(existing, box) >= 0.60:
            boxes[index] = box
            return
    boxes.append(box)


def pixels(row, label):
    return [label, *(int(row[key]) for key in SIDES)]


def assemble(proposal_file, decisions, manifest):
    proposals = {int(row['id']): row for row in read_rows(proposal_file)}
    boxes = defaultdict(list)
    for file in sorted(decisions.glob('plix_decisions_*.csv')):
        for row in read_rows(file):
            identifier = int(row['id'])
            proposal = proposals[identifier]
            label = DECISIONS.get(identifier, row['label'])
            if label == 'apple':
                label = 'greenapple'
            if label in LABELS:
                add_box(boxes[proposal['file']], pixels(proposal, label))
    for file in sorted(decisions.glob('plix_manual_*.csv')):
        for row in read_rows(file):
            label = 'greenapple' if row['label'] == 'apple' else row['label']
            if label in LABELS:
                add_box(boxes[row['file']], pixels(row, label))
    by_frame = {int(row['frame']): row['image'].removeprefix('images/')
                for row in manifest if row['round'] == 'obs1'}
    for file in sorted(decisions.glob('plix_anchor_*.json')):
        for index, marks in json.loads(file.read_text(encoding='utf-8')).items():
            name = by_frame.get(int(index))
            if name is not None:
                boxes[name] = [mark for mark in marks if mark[0] in LABELS]
    return boxes


def pick(rows, boxes, negatives, source, seed):
    rng = random.Random(seed)
    final = []
    for split, target in SPLITS.items():
        pool = []
        miniature = None
        previous_frame = -1000
        for row in rows:
            if row['split'] != split:
                continue
            name = row['image'].removeprefix('images/')
            positive = bool(boxes[name])
            if not positive and name not in negatives and split != 'test':
                continue
            image = cv2.imdecode(np.frombuffer((source / row['image']).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
            small = cv2.resize(image, (116, 65), interpolation=cv2.INTER_AREA)
            frame = int(row['frame'])
            if (miniature is not None and frame - previous_frame <= 36
                    and np.mean(cv2.absdiff(miniature, small)) < 0.48):
                continue
            pool.append((row, name, positive))
            miniature, previous_frame = small, frame
        positives = [entry for entry in pool if entry[2]]
        empty = [entry for entry in pool if not entry[2]]
        rng.shuffle(empty)
        reserve = min(len(empty), max(2, round(target * 0.15)))
        if len(positives) >= target - reserve:
            # Stratify the sampled split by labels and preserve some clean backgrounds.
            remaining = list(positives)
            rng.shuffle(remaining)
            chosen = []
            available = set(mark[0] for _, name, _ in remaining for mark in boxes[name])
            while available:
                index = max(range(len(remaining)),
                            key=lambda i: len({m[0] for m in boxes[remaining[i][1]]} & available))
                entry = remaining.pop(index)
                chosen.append(entry)
                available.difference_update(m[0] for m in boxes[entry[1]])
            selected = chosen + remaining[:target - reserve - len(chosen)] + empty[:reserve]
        else:
            selected = positives + empty[:target - len(positives)]
        print(f'{split}: kept {len(selected)} of {len(pool)} candidates ({len(positives)} with boxes)')
        final.extend((row, name) for row, name, _ in selected)
    return final


def build(args):
    manifest = read_rows(args.source / 'manifest.csv')
    boxes = assemble(args.proposals, args.decisions, manifest)
    negatives = {line.strip() for file in args.decisions.glob('plix_negative_*.txt')
                 for line in file.read_text(encoding='utf-8').splitlines() if line.strip()}
    selected = pick(manifest, boxes, negatives, args.source, args.seed)
    if any(not any(row['split'] == split and boxes[name] for row, name in selected) for split in SPLITS):
        raise ValueError('Training, validation and test must all contain labeled objects')
    for destination in (args.stage, args.workspace):
        if destination.exists():
            raise FileExistsError(f'{destination} already exists')
    for row, name in selected:
        output = args.stage / row['image']
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.source / row['image'], output)
    fields = list(manifest[0])
    with (args.stage / 'manifest.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({**row, 'objects': len(boxes[name])} for row, name in selected)
    config = {split: f'images/{split}' for split in SPLITS}
    config['names'] = dict(enumerate(LABELS))
    (args.stage / 'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    metadata = json.loads((args.source / 'collection.json').read_text(encoding='utf-8'))
    metadata.update(
        annotation_source='pixel proposals selected by assistant plus direct pixel-box review',
        image_counts=Counter(row['split'] for row, _ in selected),
        empty_image_counts=Counter(row['split'] for row, name in selected if not boxes[name]),
        source_rounds=2,
    )
    (args.stage / 'collection.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    export_workspace(args.stage, args.workspace)
    layout = json.loads((args.workspace / 'mapping.json').read_text(encoding='utf-8'))
    explicit = {record['name']: boxes[record['image'].removeprefix('images/')] for record in layout['images']}
    args.boxes.parent.mkdir(parents=True, exist_ok=True)
    args.boxes.write_text(json.dumps(explicit, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('screen_dataset'))
    parser.add_argument('--decisions', type=Path, default=Path('results'))
    parser.add_argument('--proposals', required=True, type=Path)
    parser.add_argument('--stage', required=True, type=Path)
    parser.add_argument('--workspace', required=True, type=Path)
    parser.add_argument('--boxes', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=2026)
    build(parser.parse_args())
