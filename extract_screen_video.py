"""Extract cropped, time-spaced training screenshots from a local game recording."""

import argparse
import csv
from hashlib import sha256
import math
from pathlib import Path

import cv2
import numpy as np


def interval(value):
    try:
        start, end = (float(part) for part in value.split(':'))
        if 0 <= start < end < float('inf'):
            return start, end
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('rounds must be START:END in seconds, for example 12.0:43.5')


def read_crop(value):
    try:
        x, y, width, height = (int(part) for part in value.split(','))
        if min(x, y) >= 0 and min(width, height) >= 64:
            return x, y, width, height
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('crop must be x,y,width,height, with dimensions of at least 64 pixels')


def crop_frame(frame, box):
    if box is None:
        return frame
    x, y, width, height = box
    if x + width > frame.shape[1] or y + height > frame.shape[0]:
        raise ValueError(f'Crop {box} does not fit the video frame {frame.shape[1]}x{frame.shape[0]}')
    return frame[y:y + height, x:x + width]


def signature(image):
    mini = cv2.resize(image, (160, 96), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(mini, cv2.COLOR_BGR2GRAY)


def extract_round(reader, folder, settings, fps, args):
    start, end = settings
    reader.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    rows = []
    prior = None
    hashes = set()
    next_sample = start
    while next_sample < end:
        ok, frame = reader.read()
        if not ok:
            break
        frame_index = round(reader.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        timestamp = reader.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if timestamp <= 0 and frame_index > 0:
            timestamp = frame_index / fps
        if timestamp >= end:
            break
        if timestamp + 0.001 < next_sample:
            continue
        next_sample = start + (math.floor((timestamp - start + 0.001) * args.sample_fps) + 1) / args.sample_fps
        image = crop_frame(frame, args.crop)
        mini = signature(image)
        if prior is not None and np.mean(cv2.absdiff(mini, prior)) < args.min_change:
            continue
        digest = sha256(image.tobytes()).digest()
        if digest in hashes:
            continue
        hashes.add(digest)
        ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise OSError(f'Could not encode frame at {timestamp:.3f} s')
        filename = f'frame_{len(rows) + 1:04d}_{round(1000 * timestamp):08d}.jpg'
        (folder / filename).write_bytes(jpeg.tobytes())
        rows.append({'image': filename, 'video': args.video.name, 'time_s': f'{timestamp:.3f}',
                     'width': image.shape[1], 'height': image.shape[0]})
        prior = mini
    with (folder / 'frames.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=('image', 'video', 'time_s', 'width', 'height'))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--crop', type=read_crop, help='Game area in video pixels, x,y,width,height')
    parser.add_argument('--round', type=interval, action='append',
                        help='One actual round, START:END seconds. Repeat for a multi-round recording.')
    parser.add_argument('--sample-fps', type=float, default=1.5)
    parser.add_argument('--min-change', type=float, default=0.35,
                        help='Minimum average gray-pixel change from the last saved frame, 0 to disable')
    parser.add_argument('--output', type=Path, default=Path('screen_captures'))
    args = parser.parse_args()
    if not 0 < args.sample_fps <= 10 or not 0 <= args.min_change <= 255:
        parser.error('sample FPS must be between 0 and 10 and min-change between 0 and 255')
    video = args.video.resolve()
    reader = cv2.VideoCapture(str(video))
    try:
        if not reader.isOpened():
            raise OSError(f'Cannot open video: {video}')
        fps = reader.get(cv2.CAP_PROP_FPS)
        frame_count = reader.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or fps <= 0 or not math.isfinite(frame_count) or frame_count < 1:
            raise ValueError('This recording lacks usable timing metadata. Export it as MP4 and retry.')
        duration = frame_count / fps
        rounds = sorted(args.round or [(0, duration)])
        if any(end > duration + 0.15 for _, end in rounds) or any(
            end > start for (_, end), (start, _) in zip(rounds, rounds[1:])
        ):
            raise ValueError(f'Round ranges overlap or exceed the video length ({duration:.2f} s)')
        folders = [args.output / f'{video.stem}_round_{index + 1:02d}' for index in range(len(rounds))]
        for folder in folders:
            if folder.exists():
                raise FileExistsError(f'{folder} already exists. Choose a new output directory.')
        total = 0
        for folder, bounds in zip(folders, rounds):
            folder.mkdir(parents=True)
            count = extract_round(reader, folder, bounds, fps, args)
            print(f'{folder.name}: {count} screenshots', flush=True)
            total += count
        if not total:
            raise ValueError('No screenshots were decoded in the requested intervals.')
        print(f'Extracted {total} screenshots from {len(rounds)} round(s).')
    except (ValueError, OSError) as error:
        parser.exit(1, f'{error}\n')
    finally:
        reader.release()


if __name__ == '__main__':
    main()
