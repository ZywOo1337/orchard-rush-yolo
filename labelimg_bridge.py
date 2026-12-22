"""Export a flat LabelImg workspace and import its completed YOLO annotation files."""

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SPLITS = ('train', 'val', 'test')
ANNOTATION_SOURCES = {
    'manual': 'manually annotated or explicitly confirmed negative in LabelImg',
    'assistant-pixel-review': 'assistant visually reviewed every image and exported boxes with LabelImg',
    'assistant-proposals': 'assistant-generated image-based boxes exported with LabelImg, pending full review',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lines(path):
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def read_dataset(dataset):
    import yaml

    config = yaml.safe_load((dataset / 'data.yaml').read_text(encoding='utf-8'))
    names = config['names']
    if isinstance(names, dict):
        indexed = {int(key): value for key, value in names.items()}
        if set(indexed) != set(range(len(indexed))):
            raise ValueError('Expected consecutive class IDs starting with zero.')
        classes = list(map(indexed.__getitem__, range(len(indexed))))
    else:
        classes = list(names)
    if (not classes or any(not isinstance(name, str) or not name.strip() for name in classes)
            or len(set(classes)) != len(classes)):
        raise ValueError('The dataset needs unique nonempty class names.')
    class_file = dataset / 'classes.txt'
    if class_file.is_file() and read_lines(class_file) != classes:
        raise ValueError('Dataset classes.txt does not match the class order in data.yaml.')
    manifest = dataset / 'manifest.csv'
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    paths = [Path(row['image']) for row in rows]
    if not rows or len(paths) != len(set(paths)):
        raise ValueError('The manifest needs unique dataset image paths.')
    for row, path in zip(rows, paths):
        if (path.is_absolute() or '..' in path.parts or len(path.parts) != 3
                or path.parts[:2] != ('images', row['split']) or row['split'] not in SPLITS):
            raise ValueError(f'Invalid split or image path in manifest: {path}')
    return rows, classes, config


def validate_new_directory(output, *inputs):
    if any(output == source or output in source.parents or source in output.parents for source in inputs):
        raise ValueError('Choose a new output directory beside the inputs.')
    if output.exists():
        raise FileExistsError(f'Output directory already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)


def export_workspace(dataset, output):
    dataset, output = dataset.resolve(), output.resolve()
    rows, classes, _ = read_dataset(dataset)
    validate_new_directory(output, dataset)
    with TemporaryDirectory(prefix='.labelimg-export-', dir=output.parent) as temporary:
        staging = Path(temporary) / 'workspace'
        images = staging / 'images'
        images.mkdir(parents=True)
        (staging / 'annotations').mkdir()
        (staging / 'classes.txt').write_text(''.join(name + '\n' for name in classes), encoding='utf-8')
        records = []
        for index, row in enumerate(rows, start=1):
            source = dataset / row['image']
            alias = f'{index:06d}_{source.name}'
            target = images / alias
            shutil.copy2(source, target)
            records.append({'name': alias, 'image': row['image'], 'sha256': digest(target)})
        layout = {'manifest_sha256': digest(dataset / 'manifest.csv'),
                  'classes': classes, 'images': records}
        (staging / 'mapping.json').write_text(json.dumps(layout, ensure_ascii=False, indent=2) + '\n',
                                            encoding='utf-8')
        staging.rename(output)
    print(f'LabelImg workspace has {len(rows)} images: {output}')
    print('Open images/, use classes.txt as the predefined classes, and save in YOLO format to annotations/.')


def validate_box_lines(lines, annotation, classes):
    identifiers = []
    tolerance = 0.000002
    for number, line in enumerate(lines, start=1):
        try:
            kind, cx, cy, width, height = line.split()
            kind = int(kind)
            cx, cy, width, height = map(float, (cx, cy, width, height))
        except ValueError as error:
            raise ValueError(f'{annotation.name}:{number}: expected a YOLO class and four coordinates.') from error
        if (not 0 <= kind < len(classes) or not all(math.isfinite(v) for v in (cx, cy, width, height))
                or width <= 0 or height <= 0 or not (0 <= cx <= 1 and 0 <= cy <= 1)
                or min(cx - width / 2, cy - height / 2) < -tolerance
                or max(cx + width / 2, cy + height / 2) > 1 + tolerance):
            raise ValueError(f'{annotation.name}:{number}: class ID or normalized box is out of bounds.')
        identifiers.append(kind)
    return identifiers


def author_boxes(workspace, json_path, replace=False):
    """Write explicit pixel-coordinate boxes using LabelImg's own YOLO writer."""
    try:
        from libs.yolo_io import YOLOWriter
        from PyQt5.QtGui import QImageReader
    except ImportError as error:
        raise ValueError('Run author with the Python interpreter that has LabelImg installed.') from error

    workspace = workspace.resolve()
    layout = json.loads((workspace / 'mapping.json').read_text(encoding='utf-8'))
    classes = layout['classes']
    if read_lines(workspace / 'classes.txt') != classes:
        raise ValueError('Workspace classes.txt differs from the original class order.')
    records = {entry['name']: entry for entry in layout['images']}
    boxes = json.loads(json_path.read_text(encoding='utf-8-sig'))
    if not isinstance(boxes, dict) or not boxes:
        raise ValueError('Box JSON needs an object keyed by exported image file names.')
    annotations = workspace / 'annotations'
    annotated_classes = annotations / 'classes.txt'
    if annotated_classes.exists() and read_lines(annotated_classes) != classes:
        raise ValueError('Existing LabelImg annotations use a different class order.')
    if not annotations.is_dir():
        raise ValueError('Expected the exported LabelImg annotations directory.')

    with TemporaryDirectory(prefix='.labelimg-author-', dir=workspace) as temporary:
        staging = Path(temporary)
        outputs = []
        for name, image_boxes in boxes.items():
            if Path(name).name != name or name not in records:
                raise ValueError(f'Unknown LabelImg image in box JSON: {name}')
            if not isinstance(image_boxes, list):
                raise ValueError(f'{name}: expected a list of boxes, or [] for an explicit negative.')
            image = workspace / 'images' / name
            if digest(image) != records[name]['sha256']:
                raise ValueError(f'The LabelImg image changed after export: {name}')
            size = QImageReader(str(image)).size()
            width, height = size.width(), size.height()
            if width <= 0 or height <= 0:
                raise ValueError(f'LabelImg could not read image dimensions: {image}')
            writer = YOLOWriter(str(image.parent), image.stem, (height, width, 3))
            filename = image.with_suffix('.txt').name
            output = annotations / filename
            if output.exists() and not replace:
                raise FileExistsError(f'{output} already exists. Keep the existing annotation or use --replace.')
            for number, box in enumerate(image_boxes, start=1):
                if not isinstance(box, list) or len(box) != 5:
                    raise ValueError(f'{name}:{number}: expected [class, x1, y1, x2, y2].')
                name_class, x1, y1, x2, y2 = box
                coords = x1, y1, x2, y2
                if (name_class not in classes or not all(type(v) in (int, float) and math.isfinite(v) for v in coords)
                        or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)):
                    raise ValueError(f'{name}:{number}: unknown class or box outside the {width}×{height} image.')
                writer.add_bnd_box(x1, y1, x2, y2, name_class, False)
            writer.save(list(classes), str(staging / filename))
            outputs.append(output)
        for output in outputs:
            (staging / output.name).replace(output)
        if not annotated_classes.exists():
            shutil.copy2(workspace / 'classes.txt', annotated_classes)
    print(f'Wrote {len(outputs)} explicit image annotations using LabelImg: {annotations}')


def load_workspace(dataset, workspace, rows, classes):
    layout = json.loads((workspace / 'mapping.json').read_text(encoding='utf-8'))
    if layout['manifest_sha256'] != digest(dataset / 'manifest.csv') or layout['classes'] != classes:
        raise ValueError('This LabelImg workspace belongs to a different dataset or class list.')
    if read_lines(workspace / 'classes.txt') != classes:
        raise ValueError('Workspace classes.txt differs from the original class order.')
    annotations = workspace / 'annotations'
    annotated_classes = annotations / 'classes.txt'
    if annotated_classes.is_file() and read_lines(annotated_classes) != classes:
        raise ValueError('LabelImg saved a different class order. Check the predefined classes before import.')
    records = layout['images']
    if [record['image'] for record in records] != [row['image'] for row in rows]:
        raise ValueError('LabelImg workspace image mapping differs from the source manifest.')
    by_name = {record['name']: record for record in records}
    by_stem = {Path(name).stem: record for name, record in by_name.items()}
    if (len(by_stem) != len(rows) or len(by_name) != len(rows)
            or any(Path(name).name != name for name in by_name)):
        raise ValueError('The workspace image aliases must be unique file names.')
    negatives = set()
    for name in read_lines(workspace / 'negative_images.txt'):
        record = by_name.get(name) or by_stem.get(name)
        if record is None:
            raise ValueError(f'Unknown image in negative_images.txt: {name}')
        negatives.add(record['name'])
    extras = sorted(p.name for p in annotations.glob('*.txt') if p.name != 'classes.txt' and p.stem not in by_stem)
    if extras:
        raise ValueError(f'Unexpected annotation files: {", ".join(extras[:8])}')
    missing = [name for name in by_name if name not in negatives
               and not (annotations / (Path(name).stem + '.txt')).is_file()]
    if missing:
        raise ValueError(f'{len(missing)} images still lack explicit labels or a negative entry. '
                         f'First missing: {", ".join(missing[:8])}')
    return records, annotations, negatives


def import_workspace(dataset, workspace, output, confirm_reviewed, annotation_source='manual'):
    import yaml

    if annotation_source not in ANNOTATION_SOURCES:
        raise ValueError(f'Unknown annotation source {annotation_source!r}.')
    if annotation_source == 'assistant-proposals' and confirm_reviewed:
        raise ValueError('Proposal-only annotations cannot be marked fully reviewed.')
    if annotation_source != 'assistant-proposals' and not confirm_reviewed:
        raise ValueError('After checking every image, rerun with --confirm-reviewed or import as assistant proposals.')
    dataset, workspace, output = dataset.resolve(), workspace.resolve(), output.resolve()
    rows, classes, config = read_dataset(dataset)
    validate_new_directory(output, dataset, workspace)
    records, annotations, negatives = load_workspace(dataset, workspace, rows, classes)
    collection = dataset / 'collection.json'
    meta = json.loads(collection.read_text(encoding='utf-8')) if collection.is_file() else {}
    annotated_rows, class_counts = [], {split: Counter() for split in SPLITS}
    with TemporaryDirectory(prefix='.labelimg-import-', dir=output.parent) as temporary:
        staging = Path(temporary) / 'dataset'
        for row, record in zip(rows, records):
            alias = record['name']
            staged_image = workspace / 'images' / alias
            if digest(staged_image) != record['sha256']:
                raise ValueError(f'The LabelImg image changed after export: {alias}')
            annotation = annotations / (Path(alias).stem + '.txt')
            lines = read_lines(annotation)
            identifiers = validate_box_lines(lines, annotation, classes)
            if alias in negatives and identifiers:
                raise ValueError(f'The image is marked negative and also has bounding boxes: {alias}')
            path = Path(row['image'])
            destination = staging / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(staged_image, destination)
            label_path = (staging / 'labels' / Path(*path.parts[1:])).with_suffix('.txt')
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text(''.join(line + '\n' for line in lines), encoding='ascii')
            class_counts[row['split']].update(classes[index] for index in identifiers)
            annotated_rows.append({**row, 'objects': len(lines)})
        empty_splits = [split for split, count in class_counts.items() if not count]
        if empty_splits:
            raise ValueError(f'No boxes were saved in {", ".join(empty_splits)}. '
                             'Training and evaluation need annotated objects in each split.')
        with (staging / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=annotated_rows[0])
            writer.writeheader()
            writer.writerows(annotated_rows)
        if 'annotation_source' in meta:
            meta['original_annotation_source'] = meta['annotation_source']
        meta.update(annotation_source=ANNOTATION_SOURCES[annotation_source],
                    manually_confirmed_images=len(rows) if annotation_source == 'manual' else 0,
                    assistant_reviewed_images=len(rows) if annotation_source == 'assistant-pixel-review' else 0,
                    class_counts=class_counts)
        (staging / 'collection.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n',
                                              encoding='utf-8')
        config.pop('path', None)
        config.update({split: f'images/{split}' for split in SPLITS})
        (staging / 'data.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                                           encoding='utf-8')
        shutil.copy2(workspace / 'classes.txt', staging / 'classes.txt')
        staging.rename(output)
    print(f'Imported {len(rows)} LabelImg images and preserved their original split: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    export = subcommands.add_parser('export', help='Prepare files to open in LabelImg.')
    export.add_argument('--dataset', type=Path, default=ROOT / 'screen_dataset')
    export.add_argument('--output', type=Path, default=ROOT / 'labelimg_workspace')
    author = subcommands.add_parser('author', help='Use LabelImg to save explicit boxes from pixel-coordinate JSON.')
    author.add_argument('--workspace', type=Path, default=ROOT / 'labelimg_workspace')
    author.add_argument('--boxes', type=Path, required=True,
                        help='JSON keyed by image file name, with [class, x1, y1, x2, y2] boxes per image.')
    author.add_argument('--replace', action='store_true', help='Replace existing annotation files for the given images.')
    load = subcommands.add_parser('import', help='Check complete LabelImg marks and create a training dataset.')
    load.add_argument('--dataset', type=Path, default=ROOT / 'screen_dataset')
    load.add_argument('--workspace', type=Path, default=ROOT / 'labelimg_workspace')
    load.add_argument('--output', type=Path, default=ROOT / 'screen_dataset_reviewed')
    load.add_argument('--confirm-reviewed', action='store_true', help='Confirm every image received the selected review.')
    load.add_argument('--annotation-source', choices=ANNOTATION_SOURCES, default='manual', help='Record label provenance.')
    args = parser.parse_args()
    try:
        if args.command == 'export':
            export_workspace(args.dataset, args.output)
        elif args.command == 'author':
            author_boxes(args.workspace, args.boxes, args.replace)
        else:
            import_workspace(args.dataset, args.workspace, args.output, args.confirm_reviewed, args.annotation_source)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
