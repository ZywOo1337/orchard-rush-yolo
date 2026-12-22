"""Prepare and export reviewed supplemental examples from the Plix OBS clip."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from prepare_plix_recordings import VIEWPORT


START_END = ((1, 41), (49, 120), (131, 152))
HOLDOUT_START = 131
FRAME_RATE = 60
WIDTH, HEIGHT = 925, 520
TILE_WIDTH, TILE_HEIGHT, CAPTION = 300, 169, 23


def write_image(path, image):
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise OSError(f'Unable to write image {path}')
    path.write_bytes(data.tobytes())


def load_image(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f'Unable to read image {path}')
    return image


def extract(path, output, stride):
    output.mkdir(parents=True, exist_ok=True)
    reader = cv2.VideoCapture(str(path.resolve()))
    if not reader.isOpened() or abs(reader.get(cv2.CAP_PROP_FPS) - FRAME_RATE) > 0.1:
        raise ValueError(f'Expected 60 fps OBS recording: {path}')
    x, y, width, height = VIEWPORT
    samples = {}
    try:
        for start, end in START_END:
            reader.set(cv2.CAP_PROP_POS_FRAMES, start * FRAME_RATE)
            for frame in range(start * FRAME_RATE, end * FRAME_RATE):
                if frame % stride:
                    if not reader.grab():
                        break
                    continue
                ok, picture = reader.read()
                if not ok:
                    break
                cropped = cv2.resize(picture[y:y + height, x:x + width], (WIDTH, HEIGHT),
                                     interpolation=cv2.INTER_AREA)
                key = f'obs3_f{frame:06d}'
                write_image(output / f'{key}.jpg', cropped)
                samples[key] = frame / FRAME_RATE
    finally:
        reader.release()
    return samples


def illustrate(canvas, frame, key, seconds, predictions, position):
    small = cv2.resize(frame, (TILE_WIDTH, TILE_HEIGHT), interpolation=cv2.INTER_AREA)
    left, top = position
    for idx, (kind, x1, y1, x2, y2, confidence) in enumerate(predictions, 1):
        start = (round(TILE_WIDTH * x1 / WIDTH), round(TILE_HEIGHT * y1 / HEIGHT))
        end = (round(TILE_WIDTH * x2 / WIDTH), round(TILE_HEIGHT * y2 / HEIGHT))
        color = (0, 0, 255) if kind == 'bomb' else (60, 255, 220)
        cv2.rectangle(small, start, end, color, 1)
        cv2.putText(small, f'{idx}:{kind[:3]}', (start[0], max(8, start[1] - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, .36, color, 1, cv2.LINE_AA)
    canvas[top + CAPTION:top + CAPTION + TILE_HEIGHT, left:left + TILE_WIDTH] = small
    cv2.putText(canvas, f'{seconds:.2f}s {key.removeprefix("obs3_f")}', (left + 5, top + 17),
                cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)


def review(video, output, weights, stride, reuse):
    from ultralytics import YOLO

    frame_dir = output / 'frames'
    if reuse:
        samples = {path.stem: int(path.stem.removeprefix('obs3_f')) / FRAME_RATE
                   for path in sorted(frame_dir.glob('obs3_f*.jpg'))}
        if not samples:
            raise FileNotFoundError(f'No extracted frames at {frame_dir}')
    else:
        samples = extract(video, frame_dir, stride)
    model = YOLO(str(weights.resolve()))
    entries = list(samples)
    predictions = {}
    for start in range(0, len(entries), 10):
        keys = entries[start:start + 10]
        paths = [str((frame_dir / f'{key}.jpg').resolve()) for key in keys]
        detections = model.predict(paths, stream=True, conf=.15, imgsz=640, device=0, verbose=False)
        for key, result in zip(keys, detections, strict=True):
            records = []
            for box in result.boxes:
                coords = [round(value) for value in box.xyxy[0].cpu().tolist()]
                records.append([model.names[int(box.cls)], *coords, round(float(box.conf), 3)])
            predictions[key] = records
    (output / 'predictions.json').write_text(json.dumps(predictions, indent=2) + '\n')
    grouped = list(samples.items())
    for offset in range(0, len(grouped), 20):
        canvas = np.full((5 * (TILE_HEIGHT + CAPTION), 4 * TILE_WIDTH, 3), 25, np.uint8)
        for idx, (key, seconds) in enumerate(grouped[offset:offset + 20]):
            illustrate(canvas, load_image(output / 'frames' / f'{key}.jpg'), key, seconds,
                       predictions[key], (idx % 4 * TILE_WIDTH, idx // 4 * (TILE_HEIGHT + CAPTION)))
        write_image(output / f'page_{offset // 20 + 1:02d}.jpg', canvas)
    print(f'{len(grouped)} candidate frames at {output}')


def export(source, review_path, destination, classes_file):
    if destination.exists():
        raise FileExistsError(f'{destination} must be a fresh path')
    predictions = json.loads((source / 'predictions.json').read_text())
    decisions = json.loads(review_path.read_text())
    classes = classes_file.read_text().split()
    if 'pomegranate' not in classes:
        classes.append('pomegranate')
    manifest = []
    for stem, choices in decisions.items():
        boxes = []
        for choice in choices:
            if isinstance(choice, int):
                boxes.append(predictions[stem][choice - 1][:-1])
            elif isinstance(choice, str):
                index, name = choice.split(':', 1)
                boxes.append([name, *predictions[stem][int(index) - 1][1:5]])
            else:
                boxes.append(choice)
        seconds = int(stem.removeprefix('obs3_f')) / FRAME_RATE
        split = 'test' if seconds >= HOLDOUT_START else 'train'
        images = destination / 'images' / split
        labels = destination / 'labels' / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / 'frames' / f'{stem}.jpg', images / f'{stem}.jpg')
        entries = []
        for kind, x1, y1, x2, y2 in boxes:
            if not 0 <= x1 < x2 <= WIDTH or not 0 <= y1 < y2 <= HEIGHT:
                raise ValueError(f'Bad box for {stem}: {(kind, x1, y1, x2, y2)}')
            coords = ((x1 + x2) / (2 * WIDTH), (y1 + y2) / (2 * HEIGHT),
                      (x2 - x1) / WIDTH, (y2 - y1) / HEIGHT)
            entries.append(f'{classes.index(kind)} ' + ' '.join(f'{coord:.6f}' for coord in coords))
        (labels / f'{stem}.txt').write_text(''.join(line + '\n' for line in entries))
        manifest.append((f'images/{split}/{stem}.jpg', split, seconds, len(boxes)))
    (destination / 'classes.txt').write_text('\n'.join(classes) + '\n')
    with (destination / 'manifest.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('image', 'split', 'time_s', 'objects'))
        writer.writerows(manifest)
    print(f'{len(manifest)} reviewed frames at {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    prep = operations.add_parser('review')
    prep.add_argument('video', type=Path)
    prep.add_argument('output', type=Path)
    prep.add_argument('--weights', type=Path, default=Path('weights/plix.pt'))
    prep.add_argument('--frame-stride', type=int, default=60)
    prep.add_argument('--reuse', action='store_true', help='Reuse already extracted images.')
    publish = operations.add_parser('export')
    publish.add_argument('source', type=Path)
    publish.add_argument('decisions', type=Path)
    publish.add_argument('destination', type=Path)
    publish.add_argument('--classes', type=Path, default=Path('plix_dataset/classes.txt'))
    args = parser.parse_args()
    if args.operation == 'review':
        if args.frame_stride < 1:
            parser.error('--frame-stride must be positive')
        review(args.video, args.output, args.weights, args.frame_stride, args.reuse)
    else:
        export(args.source, args.decisions, args.destination, args.classes)


if __name__ == '__main__':
    main()
