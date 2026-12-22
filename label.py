"""Review or draw YOLO boxes on each captured image in a local window."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from io import StringIO
from pathlib import Path

import pygame as pg
import yaml


ROOT = Path(__file__).resolve().parent
WINDOW_SIZE = (1140, 700)
VIEWPORT = pg.Rect(22, 72, 848, 570)
PANEL = pg.Rect(892, 72, 226, 570)
CONFIRM = pg.Rect(909, 505, 192, 43)
SKIP = pg.Rect(909, 557, 192, 34)
COLORS = ('#fa6882', '#ff9c5c', '#ffe369', '#b5df72', '#76e5d2', '#bdadff',
          '#57bcff', '#b9a276', '#e195b0', '#e3b656', '#a988e1', '#ff7bb8',
          '#82db9b', '#ff5265', '#f1e0c5', '#8ca6d9')
CHINESE = {'apple': '苹果', 'orange': '橙子', 'lemon': '柠檬',
           'kiwi': '猕猴桃', 'watermelon': '西瓜', 'bomb': '炸弹',
           'banana': '香蕉', 'coconut': '椰子', 'mango': '芒果', 'pear': '梨',
           'peach': '桃子', 'pineapple': '菠萝', 'plum': '李子', 'strawberry': '草莓',
           'fruit': '水果', 'cut_fruit': '已切水果'}


def atomic_text(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(body, encoding='utf-8', newline='')
    temporary.replace(path)


def boxes_from(path, width, height):
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        kind, cx, cy, w, h = line.split()
        cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        rect = pg.Rect(round(cx - w / 2), round(cy - h / 2), round(w), round(h))
        rect = rect.clip(pg.Rect(0, 0, width, height))
        if rect.width and rect.height:
            boxes.append((int(kind), rect))
    return boxes


def yolo_text(boxes, width, height):
    lines = []
    for kind, rect in boxes:
        x, y = (rect.left + rect.width / 2) / width, (rect.top + rect.height / 2) / height
        lines.append(f'{kind} {x:.6f} {y:.6f} {rect.width / width:.6f} {rect.height / height:.6f}')
    return ''.join(line + '\n' for line in lines)


class ReviewDataset:
    def __init__(self, source, output, blank):
        self.source = source.resolve()
        self.output = output.resolve()
        if self.source == self.output or self.source in self.output.parents or self.output in self.source.parents:
            raise ValueError('Choose a separate output directory beside the proposal dataset.')
        self.blank = blank
        manifest = self.source / 'manifest.csv'
        with manifest.open(encoding='utf-8-sig', newline='') as file:
            self.rows = list(csv.DictReader(file))
        self.images = [Path(row['image']) for row in self.rows]
        if not self.images or any(p.is_absolute() or '..' in p.parts or p.parts[0] != 'images' for p in self.images):
            raise ValueError('The manifest needs valid dataset-relative paths under images/.')
        if len(self.images) != len(set(self.images)):
            raise ValueError('The source manifest contains duplicate image paths.')
        data = yaml.safe_load((self.source / 'data.yaml').read_text(encoding='utf-8'))
        names = data['names']
        if isinstance(names, dict):
            indexed = {int(index): name for index, name in names.items()}
            if set(indexed) != set(range(len(indexed))):
                raise ValueError('The dataset needs consecutive class identifiers starting at 0.')
            self.classes = [indexed[index] for index in range(len(indexed))]
        else:
            self.classes = list(names)
        if not 1 <= len(self.classes) <= len(COLORS):
            raise ValueError(f'This reviewer supports one to {len(COLORS)} classes.')
        if any(not isinstance(name, str) or not name.strip() for name in self.classes):
            raise ValueError('All class names must be nonempty text.')
        signature = {
            'source_manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
            'mode': 'draw_from_blank' if blank else 'review_proposals',
            'classes': self.classes,
        }
        identity = self.output / 'review_session.json'
        if identity.exists():
            if json.loads(identity.read_text(encoding='utf-8')) != signature:
                raise ValueError('This review directory belongs to a different dataset or review mode.')
        elif self.output.exists() and any(self.output.iterdir()):
            raise FileExistsError('Choose an empty output directory for a new review session.')
        else:
            atomic_text(identity, json.dumps(signature, indent=2) + '\n')
        self.reviewed = {index for index, path in enumerate(self.images)
                         if self.label_at(self.output, path).is_file() and (self.output / path).is_file()}
        if len(self.reviewed) == len(self.images):
            self.finish()

    @staticmethod
    def label_at(directory, image):
        return (directory / 'labels' / Path(*image.parts[1:])).with_suffix('.txt')

    def load(self, index, proposals_only=False):
        path = self.images[index]
        image = pg.image.load(str(self.source / path)).convert()
        if not proposals_only and index in self.reviewed:
            labels = self.label_at(self.output, path)
        else:
            labels = None if self.blank else self.label_at(self.source, path)
        return image, boxes_from(labels, *image.get_size()) if labels else []

    def confirm(self, index, boxes, width, height):
        image = self.images[index]
        destination = self.output / image
        if not destination.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + '.tmp')
            shutil.copy2(self.source / image, temporary)
            temporary.replace(destination)
        atomic_text(self.label_at(self.output, image), yolo_text(boxes, width, height))
        self.reviewed.add(index)
        if len(self.reviewed) == len(self.images):
            self.finish()

    def finish(self):
        collection_path = self.source / 'collection.json'
        collection = json.loads(collection_path.read_text(encoding='utf-8')) if collection_path.exists() else {}
        source_desc = ('manually drawn and confirmed in the local label reviewer' if self.blank
                       else 'initial annotations manually reviewed and confirmed image by image')
        original_source = collection.get('annotation_source')
        if original_source:
            collection['original_annotation_source'] = original_source
        source_counts = collection.pop('class_counts', None)
        if source_counts is not None:
            collection['proposal_class_counts'] = source_counts
        reviewed_counts = {}
        rows = []
        for row, image in zip(self.rows, self.images):
            rows_for_image = self.label_at(self.output, image).read_text(encoding='utf-8').splitlines()
            reviewed_counts.setdefault(row['split'], Counter()).update(
                self.classes[int(line.split()[0])] for line in rows_for_image)
            rows.append({**row, 'objects': len(rows_for_image)})
        collection.update(annotation_source=source_desc, manually_confirmed_images=len(self.reviewed),
                          class_counts=reviewed_counts)
        manifest = StringIO(newline='')
        writer = csv.DictWriter(manifest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
        atomic_text(self.output / 'manifest.csv', manifest.getvalue())
        atomic_text(self.output / 'collection.json', json.dumps(collection, indent=2) + '\n')
        dataset_yaml = yaml.safe_load((self.source / 'data.yaml').read_text(encoding='utf-8'))
        dataset_yaml.pop('path', None)
        for split in ('train', 'val', 'test'):
            dataset_yaml[split] = f'images/{split}'
        atomic_text(self.output / 'data.yaml', yaml.safe_dump(dataset_yaml, allow_unicode=True, sort_keys=False))


class Reviewer:
    def __init__(self, dataset, screen):
        self.data = dataset
        self.screen = screen
        self.title_font = pg.font.SysFont('microsoftyahei,simhei,arial', 24, bold=True)
        self.body_font = pg.font.SysFont('microsoftyahei,simhei,arial', 15)
        self.film_font = pg.font.SysFont('consolas,monospace', 13)
        self.active = 0
        self.show_boxes = True
        self.drafts = {}
        self.index = None
        self.selected = None
        self.drag_start = None
        first_pending = self.next_pending(-1)
        self.load(0 if first_pending is None else first_pending)

    def next_pending(self, start):
        count = len(self.data.images)
        pending = ((start + step) % count for step in range(1, count + 1))
        return next((index for index in pending if index not in self.data.reviewed), None)

    def load(self, index):
        if self.index is not None:
            self.drafts[self.index] = self.boxes
        self.index = index
        self.image, saved = self.data.load(index)
        self.boxes = self.drafts.get(index, saved)
        self.width, self.height = self.image.get_size()
        scale = min(VIEWPORT.width / self.width, VIEWPORT.height / self.height)
        size = (max(1, round(self.width * scale)), max(1, round(self.height * scale)))
        self.preview = pg.transform.smoothscale(self.image, size)
        self.preview_rect = self.preview.get_rect(center=VIEWPORT.center)
        self.selected = None
        self.drag_start = None

    def image_point(self, pos):
        return (max(0, min(self.width, round((pos[0] - self.preview_rect.x) * self.width / self.preview_rect.width))),
                max(0, min(self.height, round((pos[1] - self.preview_rect.y) * self.height / self.preview_rect.height))))

    def preview_box(self, rect):
        return pg.Rect(self.preview_rect.x + round(rect.x * self.preview_rect.width / self.width),
                       self.preview_rect.y + round(rect.y * self.preview_rect.height / self.height),
                       round(rect.width * self.preview_rect.width / self.width),
                       round(rect.height * self.preview_rect.height / self.height))

    def drag_rect(self, end):
        ax, ay = self.drag_start
        bx, by = self.image_point(end)
        return pg.Rect(min(ax, bx), min(ay, by), abs(ax - bx), abs(ay - by))

    def find_box(self, pos):
        point = self.image_point(pos)
        candidates = (i for i, (kind, box) in enumerate(self.boxes) if box.collidepoint(point))
        return min(candidates, key=lambda i: self.boxes[i][1].width * self.boxes[i][1].height, default=None)

    def set_class(self, kind):
        self.active = kind
        if self.selected is not None:
            self.boxes[self.selected] = (kind, self.boxes[self.selected][1])

    def discard(self, index):
        if index is not None:
            self.boxes.pop(index)
            self.selected = None

    def confirm(self):
        self.data.confirm(self.index, self.boxes, self.width, self.height)
        self.skip()

    def skip(self):
        index = self.next_pending(self.index)
        if index is not None:
            self.load(index)

    def event(self, event):
        if event.type == pg.KEYDOWN:
            if event.key == pg.K_RETURN:
                self.confirm()
            elif event.key in (pg.K_LEFT, pg.K_RIGHT):
                offset = -1 if event.key == pg.K_LEFT else 1
                self.load((self.index + offset) % len(self.data.images))
            elif pg.K_1 <= event.key < pg.K_1 + min(9, len(self.data.classes)):
                self.set_class(event.key - pg.K_1)
            elif event.key in (pg.K_DELETE, pg.K_BACKSPACE):
                self.discard(self.selected)
            elif event.key == pg.K_b:
                self.show_boxes = not self.show_boxes
            elif event.key == pg.K_u:
                self.image, self.boxes = self.data.load(self.index, proposals_only=True)
                self.selected = None
        elif event.type == pg.MOUSEBUTTONDOWN:
            if event.button == 1 and CONFIRM.collidepoint(event.pos):
                self.confirm()
            elif event.button == 1 and SKIP.collidepoint(event.pos):
                self.skip()
            elif event.button == 1 and (kind := self.palette_hit(event.pos)) is not None:
                self.set_class(kind)
            elif self.preview_rect.collidepoint(event.pos):
                if event.button == 1:
                    self.drag_start = self.image_point(event.pos)
                elif event.button == 3:
                    self.discard(self.find_box(event.pos))
        elif event.type == pg.MOUSEBUTTONUP and event.button == 1 and self.drag_start is not None:
            box = self.drag_rect(event.pos)
            self.drag_start = None
            if box.width >= 4 and box.height >= 4:
                self.boxes.append((self.active, box))
                self.selected = None
                self.show_boxes = True
            elif self.preview_rect.collidepoint(event.pos):
                self.selected = self.find_box(event.pos)

    def class_button(self, kind):
        if len(self.data.classes) <= 6:
            return pg.Rect(909, 137 + kind * 47, 192, 37)
        row, column = divmod(kind, 2)
        return pg.Rect(909 + column * 99, 128 + row * 37, 93, 31)

    def palette_hit(self, pos):
        return next((kind for kind in range(len(self.data.classes))
                     if self.class_button(kind).collidepoint(pos)), None)

    def write(self, message, pos, color='#dce8e1', font=None):
        self.screen.blit((font or self.body_font).render(message, True, color), pos)

    def class_caption(self, kind, name, width):
        caption = f'{kind + 1}  {CHINESE.get(name, name)}'
        if self.body_font.size(caption)[0] <= width:
            return caption
        while self.body_font.size(caption + '…')[0] > width:
            caption = caption[:-1]
        return caption + '…'

    def draw(self):
        self.screen.fill('#0d191d')
        self.write('水果目标框标注', (22, 14), font=self.title_font)
        total = len(self.data.images)
        progress = len(self.data.reviewed)
        self.write(f'已人工确认 {progress} / {total}', (910, 25), '#a9d6b5')
        if progress == total:
            self.write('已导出 YOLO 数据集', (909, 610), '#bfe1ad')
        pg.draw.rect(self.screen, '#14242a', VIEWPORT, border_radius=7)
        pg.draw.rect(self.screen, '#14242a', PANEL, border_radius=7)
        self.screen.blit(self.preview, self.preview_rect)
        if self.show_boxes:
            self.screen.set_clip(self.preview_rect)
            for i, (kind, rect) in enumerate(self.boxes):
                viewed = self.preview_box(rect)
                color = COLORS[kind]
                pg.draw.rect(self.screen, color, viewed, 3 if i == self.selected else 2)
                self.write(self.data.classes[kind], (viewed.left + 4, viewed.top + 2), color, self.film_font)
            if self.drag_start:
                pg.draw.rect(self.screen, COLORS[self.active], self.preview_box(self.drag_rect(pg.mouse.get_pos())), 2)
            self.screen.set_clip(None)
        self.write('目标类别', (909, 94), '#e3eee5')
        for kind, name in enumerate(self.data.classes):
            button = self.class_button(kind)
            pg.draw.rect(self.screen, '#2d4847' if kind == self.active else '#1e3037', button, border_radius=5)
            pg.draw.circle(self.screen, COLORS[kind], (button.x + 10, button.centery), 4)
            caption = self.class_caption(kind, name, button.width - 23)
            self.write(caption, (button.x + 18, button.centery - self.body_font.get_height() // 2))
        self.write('拖动新建，点击选中，右键删除', (908, 435), '#a7beb8')
        help_text = '按 1 至 9 或点击类别' if len(self.data.classes) > 9 else '选中后按类别键可改标签'
        self.write(help_text, (908, 463), '#a7beb8')
        pg.draw.rect(self.screen, '#bfe1ad', CONFIRM, border_radius=5)
        self.write('确认并继续  [Enter]', (928, 515), '#19312b')
        pg.draw.rect(self.screen, '#22353b', SKIP, border_radius=5)
        self.write('下一张待标注', (926, 563), '#a7beb8')
        path = self.data.images[self.index]
        state = '已确认' if self.index in self.data.reviewed else '待确认'
        self.write(f'{self.index + 1}/{total}   {path.parts[1]}  {path.name}   {state}', (22, 653))
        self.write('← / →  翻页     B  显隐     U  载入初始框', (495, 653), '#a7beb8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--output', type=Path, default=ROOT / 'dataset_reviewed')
    parser.add_argument('--blank', action='store_true', help='Draw boxes manually from scratch.')
    args = parser.parse_args()
    dataset = ReviewDataset(args.dataset, args.output, args.blank)
    pg.init()
    try:
        screen = pg.display.set_mode(WINDOW_SIZE)
        pg.display.set_caption('YOLO 水果目标框标注')
        clock = pg.time.Clock()
        reviewer = Reviewer(dataset, screen)
        while True:
            for event in pg.event.get():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    return
                reviewer.event(event)
            reviewer.draw()
            pg.display.flip()
            clock.tick(30)
    finally:
        pg.quit()


if __name__ == '__main__':
    main()
