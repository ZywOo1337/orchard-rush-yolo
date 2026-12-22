"""Merge prior screen crops, reviewed OBS additions and tracked pomegranate events."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import yaml

from labelimg_bridge import export_workspace


ROOT = Path(__file__).resolve().parent
SPLITS = ('train', 'val', 'test')
FIELDS = ('image', 'split', 'video', 'frame', 'time_s', 'width', 'height', 'objects', 'review_set', 'event')
NEW_VIDEO = '2026-12-07 12-25-14.mp4'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def image_frame(stem):
    number = re.search(r'_f(\d+)$', stem)
    if number is None:
        raise ValueError(f'Cannot recover the OBS frame number from {stem}')
    return int(number.group(1))


def read_normalized(path, classes):
    marks = []
    for line in path.read_text(encoding='ascii').splitlines():
        if not line.strip():
            continue
        kind, x, y, w, h = line.split()
        marks.append((classes[int(kind)], *(float(v) for v in (x, y, w, h))))
    return marks


def existing(folder, review_set):
    labels = (folder / 'classes.txt').read_text(encoding='utf-8').splitlines()
    for row in rows(folder / 'manifest.csv'):
        image = folder / row['image']
        label = (folder / 'labels' / row['split'] / image.name).with_suffix('.txt')
        yield image, row['split'], row.get('video') or row.get('source') or NEW_VIDEO, row['time_s'], (
            row.get('event') or row.get('segment') or ''), review_set, read_normalized(label, labels)


def hard_negatives(folder):
    for row in rows(folder / 'manifest.csv'):
        source = folder / row['image']
        yield source, 'train', NEW_VIDEO, row['time_s'], '', 'false_positive_background', []


def pomegranates(table, images):
    groups = defaultdict(list)
    data = rows(table)
    for row in data:
        groups[row['file']].append(row)
    for filename, group in groups.items():
        first = group[0]
        marks = []
        for row in group:
            if not row['label']:
                continue
            x1, y1, x2, y2 = (int(row[key]) for key in ('left', 'top', 'right', 'bottom'))
            if not (0 <= x1 < x2 <= 925 and 0 <= y1 < y2 <= 520):
                raise ValueError(f'Invalid pixel box for {filename}')
            marks.append((row['label'], (x1 + x2) / 1850, (y1 + y2) / 1040,
                          (x2 - x1) / 925, (y2 - y1) / 520))
        yield (images / filename, first['split'], first['source'], first['time_s'], first['event'],
               'pomegranate_event', marks)


def record_dataset(output, inputs, classes):
    records, by_image = [], {}
    duplicates = 0
    source_frames, hashes = {}, {}
    id_by_class = {name: i for i, name in enumerate(classes)}
    counts = {split: Counter() for split in SPLITS}
    for image, split, video, seconds, event, review_set, marks in inputs:
        frame = image_frame(image.stem)
        frame_key = (video, frame)
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        previous = source_frames.get(frame_key) or hashes.get(digest)
        if previous is not None:
            if previous != split:
                raise ValueError(f'Duplicate sample in different splits: {video} frame {frame}')
            duplicates += 1
            continue
        source_frames[frame_key] = hashes[digest] = split
        path = Path('images') / split / image.name
        destination = output / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        label_path = (output / 'labels' / split / image.name).with_suffix('.txt')
        label_path.parent.mkdir(parents=True, exist_ok=True)
        normalized, pixels = [], []
        for label, x, y, w, h in marks:
            if label not in id_by_class:
                raise ValueError(f'Unknown class {label!r} in {image}')
            left, top = max(0, round((x - w / 2) * 925)), max(0, round((y - h / 2) * 520))
            right, bottom = min(925, round((x + w / 2) * 925)), min(520, round((y + h / 2) * 520))
            if right <= left or bottom <= top:
                raise ValueError(f'Empty annotation for {image}')
            pixels.append([label, left, top, right, bottom])
            normalized.append(f'{id_by_class[label]} {x:.8f} {y:.8f} {w:.8f} {h:.8f}')
            counts[split][label] += 1
        shutil.copyfile(image, destination)
        label_path.write_text('\n'.join(normalized) + ('\n' if normalized else ''), encoding='ascii')
        by_image[path.as_posix()] = pixels
        records.append(dict(image=path.as_posix(), split=split, video=video, frame=frame,
                            time_s=seconds, width=925, height=520, objects=len(normalized),
                            review_set=review_set, event=event))
    with (output / 'manifest.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    configuration = {split: f'images/{split}' for split in SPLITS}
    configuration['names'] = dict(enumerate(classes))
    (output / 'classes.txt').write_text('\n'.join(classes) + '\n', encoding='utf-8')
    (output / 'data.yaml').write_text(yaml.safe_dump(configuration, sort_keys=False), encoding='utf-8')
    metadata = {
        'annotation_source': 'AI-assisted visual frame review and YOLO boxes saved in LabelImg format',
        'human_confirmed_images': 0,
        'image_counts': Counter(row['split'] for row in records),
        'empty_images': Counter(row['split'] for row in records if not row['objects']),
        'annotation_counts': counts,
        'review_sets': Counter(row['review_set'] for row in records),
        'same_split_duplicates_skipped': duplicates,
        'split_note': ('Keeps prior splits. New continuous round has a separated 131–151 s test section. '
                       'Pomegranate frames are grouped by event, with no event shared across splits.'),
        'viewport_xywh': [190, 312, 1850, 1040],
        'resolution': [925, 520],
    }
    (output / 'collection.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return metadata, by_image


def save_in_labelimg(output, workspace, interpreter, by_image):
    export_workspace(output, workspace)
    layout = json.loads((workspace / 'mapping.json').read_text(encoding='utf-8'))
    box_path = workspace / 'reviewed_boxes.json'
    boxes = {record['name']: by_image[record['image']] for record in layout['images']}
    box_path.write_text(json.dumps(boxes, indent=2) + '\n', encoding='utf-8')
    subprocess.run([str(interpreter), '-X', 'utf8', str(ROOT / 'labelimg_bridge.py'), 'author',
                    '--workspace', str(workspace), '--boxes', str(box_path)], check=True)
    for record in layout['images']:
        source = workspace / 'annotations' / (Path(record['name']).stem + '.txt')
        destination = (output / record['image'].replace('images/', 'labels/', 1)).with_suffix('.txt')
        shutil.copyfile(source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=ROOT / 'plix_dataset')
    parser.add_argument('--reviewed', type=Path, default=ROOT / 'plix_update_dataset')
    parser.add_argument('--hardneg', type=Path, default=ROOT / 'plix_update_hardneg')
    parser.add_argument('--pomegranate-csv', type=Path, default=ROOT / 'results' / 'plix_pomegranate_boxes.csv')
    parser.add_argument('--pomegranate-images', type=Path, default=ROOT / 'results' / 'plix_pomegranate_frames')
    parser.add_argument('--output', type=Path, default=ROOT / 'plix_dataset_v2')
    parser.add_argument('--workspace', type=Path, default=ROOT / 'labelimg_workspace_plix_v2')
    parser.add_argument('--labelimg-python', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.workspace.exists():
        parser.error('Choose new output and LabelImg workspace directories')
    if not args.labelimg_python.is_file():
        parser.error('Set --labelimg-python to the Python executable in the LabelImg environment')
    classes = (args.base / 'classes.txt').read_text(encoding='utf-8').splitlines() + ['pomegranate']
    inputs = [*existing(args.base, 'v1'), *existing(args.reviewed, 'obs3_visual_review'),
              *pomegranates(args.pomegranate_csv, args.pomegranate_images)]
    if (args.hardneg / 'manifest.csv').is_file():
        inputs.extend(hard_negatives(args.hardneg))
    metadata, by_image = record_dataset(args.output, inputs, classes)
    save_in_labelimg(args.output, args.workspace, args.labelimg_python, by_image)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
