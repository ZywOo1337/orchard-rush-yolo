"""Extract the selected OBS footage into a split-preserving annotation dataset."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import cv2
import yaml


VIEWPORT = (190, 312, 1850, 1040)
IMAGE_SIZE = (925, 520)
CLASSES = ('apple', 'banana', 'coconut', 'kiwi', 'lemon', 'mango', 'orange',
           'pear', 'peach', 'pineapple', 'plum', 'pomegranate', 'strawberry', 'watermelon', 'bomb')
FIRST_RECORDING = {
    'train': ((0.4, 28.5), (62.8, 79.5), (89.4, 116.0)),
    'val': ((31.5, 53.0),),
}
SECOND_RECORDING = {'test': ((6.7, 39.8), (49.4, 69.9))}


def capture(video, recording, ranges, folder, rows):
    reader = cv2.VideoCapture(str(video.resolve()))
    x, y, width, height = VIEWPORT
    try:
        fps = reader.get(cv2.CAP_PROP_FPS)
        if not reader.isOpened() or abs(fps - 60) > 0.1:
            raise ValueError(f'Expected the 60 fps OBS recording: {video}')
        if reader.get(cv2.CAP_PROP_FRAME_WIDTH) < x + width or reader.get(cv2.CAP_PROP_FRAME_HEIGHT) < y + height:
            raise ValueError(f'The game crop does not fit {video}')
        for split, pieces in ranges.items():
            stride = 30 if split == 'test' else 12
            for piece, (start, end) in enumerate(pieces, 1):
                first = math.ceil(start * fps / stride) * stride
                reader.set(cv2.CAP_PROP_POS_FRAMES, first)
                for index in range(first, math.ceil(end * fps)):
                    if index % stride:
                        if not reader.grab():
                            break
                        continue
                    ok, frame = reader.read()
                    if not ok:
                        break
                    picture = cv2.resize(frame[y:y + height, x:x + width], IMAGE_SIZE, interpolation=cv2.INTER_AREA)
                    stem = f'obs{recording}_f{index:06d}'
                    image = folder / 'images' / split / f'{stem}.jpg'
                    good, jpeg = cv2.imencode('.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not good:
                        raise OSError(f'JPEG encoding failed at {video.name}, frame {index}')
                    image.write_bytes(jpeg.tobytes())
                    (folder / 'labels' / split / f'{stem}.txt').touch()
                    rows.append({'image': image.relative_to(folder).as_posix(), 'split': split,
                                 'round': f'obs{recording}', 'video': video.name,
                                 'segment': f'{split}_{piece}', 'frame': index,
                                 'time_s': f'{index / fps:.3f}', 'width': IMAGE_SIZE[0],
                                 'height': IMAGE_SIZE[1], 'objects': 0})
    finally:
        reader.release()


def prepare(first, second, output):
    if output.exists():
        raise FileExistsError(f'{output} already exists')
    for split in ('train', 'val', 'test'):
        (output / 'images' / split).mkdir(parents=True)
        (output / 'labels' / split).mkdir(parents=True)
    rows = []
    capture(first, 1, FIRST_RECORDING, output, rows)
    capture(second, 2, SECOND_RECORDING, output, rows)
    with (output / 'manifest.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    config = {'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
              'names': dict(enumerate(CLASSES))}
    (output / 'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    (output / 'classes.txt').write_text('\n'.join(CLASSES) + '\n', encoding='utf-8')
    counts = Counter(row['split'] for row in rows)
    collection = {'annotation_source': 'unannotated frames from two user-provided OBS recordings',
                  'image_counts': counts, 'source_rounds': 2,
                  'split_method': 'buffered time-block train/val in recording 1; independent recording 2 test',
                  'viewport_xywh': VIEWPORT, 'resolution': IMAGE_SIZE,
                  'first_recording_intervals_seconds': FIRST_RECORDING,
                  'second_recording_intervals_seconds': SECOND_RECORDING}
    (output / 'collection.json').write_text(json.dumps(collection, indent=2) + '\n', encoding='utf-8')
    print(f'{len(rows)} candidates: {dict(counts)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('--output', default=Path('screen_dataset'), type=Path)
    args = parser.parse_args()
    prepare(args.first, args.second, args.output)
