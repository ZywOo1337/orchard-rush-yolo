"""Capture original game frames and prepare editable YOLO annotation proposals."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import pygame as pg

from game import CLASSES, DIFFICULTIES, FPS, HEIGHT, THEMES, WIDTH, Orchard


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset'
FRAMES_PER_ROUND = 12
SPLIT_COUNTS = {'train': 21, 'val': 6, 'test': 3}


def write_yaml(folder):
    names = '\n'.join(f'  {number}: {name}' for number, name in enumerate(CLASSES))
    (folder / 'data.yaml').write_text(
        f'train: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n',
        encoding='utf-8',
    )


def yolo_line(kind, rect):
    center_x = (rect.x + rect.width / 2) / WIDTH
    center_y = (rect.y + rect.height / 2) / HEIGHT
    return f'{kind} {center_x:.6f} {center_y:.6f} {rect.width / WIDTH:.6f} {rect.height / HEIGHT:.6f}'


def capture_round(surface, seed, difficulty, theme):
    game = Orchard(difficulty, theme, seed, 42)
    sampler = random.Random(seed + 4189)
    next_capture = 0.78 * FPS
    cursor = None
    captured = 0
    for _ in range(39 * FPS):
        game.step()
        # A random swipe supplies occasional particles and motion trails in the data.
        if game.tick % 139 == 39:
            cursor = (sampler.randrange(80, WIDTH - 200), sampler.randrange(110, HEIGHT - 35))
            game.mouse(pg.event.Event(pg.MOUSEBUTTONDOWN, pos=cursor, button=1))
        elif cursor and game.tick % 139 in range(40, 46):
            cursor = (cursor[0] + 27, cursor[1] - 4)
            game.mouse(pg.event.Event(pg.MOUSEMOTION, pos=cursor))
        elif cursor and game.tick % 139 == 46:
            game.mouse(pg.event.Event(pg.MOUSEBUTTONUP, pos=cursor, button=1))
        if game.tick < next_capture:
            continue
        boxes = game.draw(surface, collect_boxes=True)
        if not boxes:
            next_capture += 8
            continue
        yield game.tick, boxes
        captured += 1
        if captured == FRAMES_PER_ROUND:
            return
        next_capture = game.tick + sampler.randint(60, 128)
    raise RuntimeError(f'Round {seed} did not yield enough frames')


def collect(folder):
    if (folder / 'manifest.csv').exists():
        raise FileExistsError(f'{folder} already has a manifest. Choose a new output directory.')
    pg.font.init()
    surface = pg.Surface((WIDTH, HEIGHT))
    rows = []
    class_counts = {split: Counter() for split in SPLIT_COUNTS}
    round_index = 0
    for split, rounds in SPLIT_COUNTS.items():
        images = folder / 'images' / split
        labels = folder / 'labels' / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for local_index in range(rounds):
            difficulty = tuple(DIFFICULTIES)[local_index % 3]
            theme = tuple(THEMES)[(local_index + local_index // 3 + round_index // 9) % 3]
            seed = 20261207 + 2129 * round_index
            round_id = f'round_{round_index + 1:02d}'
            round_index += 1
            for tick, boxes in capture_round(surface, seed, difficulty, theme):
                stem = f'{round_id}_{tick:04d}'
                image_path = images / f'{stem}.jpg'
                label_path = labels / f'{stem}.txt'
                pg.image.save(surface, str(image_path))
                label_path.write_text('\n'.join(yolo_line(kind, rect) for kind, rect in boxes) + '\n',
                                      encoding='ascii')
                class_counts[split].update(CLASSES[kind] for kind, _ in boxes)
                rows.append({'image': image_path.relative_to(folder).as_posix(), 'split': split,
                             'round': round_id, 'seed': seed, 'difficulty': difficulty,
                             'theme': theme, 'time_s': round(tick / FPS, 3), 'objects': len(boxes)})
    with (folder / 'manifest.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_yaml(folder)
    (folder / 'collection.json').write_text(json.dumps({
        'annotation_source': 'game-render-derived proposals; not human reviewed',
        'resolution': [WIDTH, HEIGHT],
        'round_counts': SPLIT_COUNTS,
        'image_counts': {split: count * FRAMES_PER_ROUND for split, count in SPLIT_COUNTS.items()},
        'class_counts': class_counts,
    }, indent=2), encoding='utf-8')
    print(f'Captured {len(rows)} images in {folder}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA)
    collect(parser.parse_args().output.resolve())
