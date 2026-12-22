"""Orchard Rush, an original offline Pygame slicing game."""

import argparse
import math
import random
from dataclasses import dataclass
from functools import lru_cache

import pygame as pg


WIDTH, HEIGHT = 848, 540
FPS = 60
FIELD = pg.Rect(0, 58, WIDTH, HEIGHT - 58)
CLASSES = ('apple', 'orange', 'lemon', 'kiwi', 'watermelon', 'bomb')
POINTS = (10, 12, 12, 15, 18, 0)
PALETTE = ('#f05a66', '#ffa14c', '#ffe464', '#92c954', '#f9798c', '#a7adbf')


@dataclass(frozen=True)
class Difficulty:
    interval: float
    wave_size: tuple[int, int]
    speed: float


DIFFICULTIES = {
    'easy': Difficulty(1.34, (2, 3), 0.85),
    'normal': Difficulty(1.12, (3, 4), 1.05),
    'hard': Difficulty(0.88, (4, 5), 1.28),
}

THEMES = {
    'grove': ('#193639', '#0b181d', '#609078', '#cce7a9'),
    'dusk': ('#4a3447', '#221d2d', '#ac777b', '#ffd3a7'),
    'lagoon': ('#253b56', '#101f31', '#6288ad', '#bedfff'),
}


def mix(a, b, fraction):
    start, end = pg.Color(a), pg.Color(b)
    return tuple(round(start[i] + (end[i] - start[i]) * fraction) for i in range(3))


@lru_cache
def font(size, bold=False):
    return pg.font.SysFont('bahnschrift,segoeui,arial', size, bold=bold)


def label(surface, message, size, color, x, y, bold=False):
    surface.blit(font(size, bold).render(message, True, color), (x, y))


@lru_cache
def background(theme):
    upper, lower, accent, light = THEMES[theme]
    surface = pg.Surface((WIDTH, HEIGHT))
    artwork = random.Random(list(THEMES).index(theme) + 279)
    for y in range(HEIGHT):
        pg.draw.line(surface, mix(upper, lower, y / HEIGHT), (0, y), (WIDTH, y))
    sun = (660 if theme != 'dusk' else 195, 170)
    for radius in range(116, 32, -5):
        pg.draw.circle(surface, mix(upper, accent, (117 - radius) / 250), sun, radius)
    pg.draw.circle(surface, mix(upper, light, 0.35), sun, 31)
    for layer in range(3):
        points = [(x, round(345 + layer * 49 + 23 * math.sin(x / (65 + layer * 16) + layer)))
                  for x in range(0, WIDTH + 21, 20)]
        pg.draw.polygon(surface, mix(upper, lower, 0.55 + 0.18 * layer),
                        points + [(WIDTH, HEIGHT), (0, HEIGHT)])
    for _ in range(190):
        x, y = artwork.randrange(WIDTH), artwork.randrange(58, HEIGHT)
        color = mix(surface.get_at((x, y)), accent, artwork.uniform(0.05, 0.21))
        pg.draw.circle(surface, color, (x, y), artwork.choice((1, 1, 2)))
    for x in (15, 29, WIDTH - 30, WIDTH - 16):
        pg.draw.line(surface, mix(lower, accent, 0.29), (x, 68), (x, HEIGHT - 7))
    return surface


@lru_cache
def sprite(kind):
    """Draw original fruit sprites at a common size for smooth resampling."""
    s = pg.Surface((120, 120), pg.SRCALPHA)
    ellipse = pg.draw.ellipse
    circle = pg.draw.circle
    polygon = pg.draw.polygon
    if kind in (0, 1):
        shades = (('#a82345', '#df3d57', '#ff6770') if kind == 0
                  else ('#bf5b21', '#ed892d', '#ffb04e'))
        poly = [(20, 38), (37, 24), (57, 28), (72, 23), (94, 31), (105, 51),
                (101, 82), (84, 103), (67, 108), (56, 104), (40, 108), (23, 93),
                (14, 71), (14, 52)]
        if kind == 0:
            polygon(s, shades[0], poly)
            polygon(s, shades[1], [(x, y - 4) for x, y in poly])
        else:
            circle(s, shades[0], (60, 65), 47)
            circle(s, shades[1], (59, 60), 45)
        ellipse(s, shades[2], (25, 33, 45, 48))
        ellipse(s, '#ffddd0' if kind == 0 else '#fff0ad', (31, 38, 16, 9))
        pg.draw.line(s, '#71494c', (59, 31), (64, 14), 5)
        polygon(s, '#83d872', [(62, 24), (76, 11), (97, 13), (85, 28), (72, 30)])
        if kind == 1:
            for x, y in ((69, 54), (83, 45), (83, 73), (59, 88), (73, 89), (39, 75), (91, 60)):
                circle(s, '#c96930', (x, y), 2)
    elif kind == 2:
        shape = [(10, 70), (17, 50), (37, 30), (65, 23), (89, 27), (109, 38),
                 (104, 55), (98, 77), (79, 96), (49, 102), (29, 93), (15, 91)]
        polygon(s, '#bca43c', [(x, y + 5) for x, y in shape])
        polygon(s, '#f8d852', shape)
        ellipse(s, '#ffed83', (29, 33, 61, 34))
        ellipse(s, '#fff7c2', (45, 39, 25, 8))
    elif kind == 3:
        ellipse(s, '#684537', (12, 18, 97, 91))
        ellipse(s, '#ac7b4f', (11, 14, 96, 89))
        ellipse(s, '#ccda68', (20, 17, 82, 79))
        ellipse(s, '#83b947', (24, 21, 75, 71))
        ellipse(s, '#e6eca6', (47, 39, 28, 32))
        for n in range(12):
            angle = n * math.tau / 12
            x, y = 61 + 23 * math.cos(angle), 55 + 24 * math.sin(angle)
            ellipse(s, '#404238', (round(x), round(y), 4, 6))
    elif kind == 4:
        polygon(s, '#367354', [(10, 38), (111, 38), (102, 68), (84, 92), (61, 104), (37, 93), (20, 69)])
        polygon(s, '#b4d27d', [(12, 38), (108, 38), (99, 64), (82, 86), (61, 97), (39, 86), (24, 65)])
        polygon(s, '#f67684', [(16, 37), (105, 37), (93, 67), (79, 83), (60, 90), (40, 80), (25, 60)])
        pg.draw.line(s, '#ffa8a3', (21, 41), (99, 41), 3)
        for x, y in ((34, 50), (53, 55), (74, 51), (88, 54), (45, 64), (64, 69), (78, 66), (57, 81)):
            ellipse(s, '#64374b', (x, y, 4, 7))
    else:
        circle(s, '#929db3', (54, 66), 43)
        circle(s, '#242535', (54, 66), 40)
        circle(s, '#3c4258', (51, 60), 35)
        ellipse(s, '#68768d', (27, 37, 42, 23))
        ellipse(s, '#222735', (37, 23, 26, 12))
        pg.draw.lines(s, '#d4a76e', False, [(49, 29), (53, 16), (61, 10), (73, 13), (79, 20)], 6)
        for a, b in (((76, 13), (73, 4)), ((81, 13), (86, 5)), ((85, 18), (96, 15)), ((85, 23), (94, 29))):
            pg.draw.line(s, '#ffb961', a, b, 3)
        circle(s, '#fff0a8', (81, 19), 5)
        polygon(s, '#f89671', [(54, 60), (41, 78), (53, 78), (48, 90), (67, 70), (56, 70)])
    return s


@lru_cache(maxsize=600)
def transformed(kind, size, angle):
    result = pg.transform.rotozoom(sprite(kind), angle, size / 120)
    return result, result.get_bounding_rect(min_alpha=80)


@dataclass
class Item:
    kind: int
    x: float
    y: float
    vx: float
    vy: float
    size: int
    angle: float
    spin: float
    gravity: float
    resolved: bool = False


def segment_distance(a, b, x, y):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length_sq = dx * dx + dy * dy
    t = max(0, min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / length_sq)) if length_sq else 0
    return math.hypot(a[0] + t * dx - x, a[1] + t * dy - y)


class Orchard:
    def __init__(self, difficulty, theme, seed, seconds):
        self.difficulty = difficulty
        self.theme = theme
        self.spec = DIFFICULTIES[difficulty]
        self.rng = random.Random(seed)
        self.fx_rng = random.Random(seed + 51359)
        self.seconds = seconds
        self.tick = 0
        self.items = []
        self.particles = []
        self.trail = []
        self.cursor = None
        self.slicing = False
        self.wave_at = 22
        self.score = self.hits = self.misses = self.bombs_hit = self.bombs_seen = 0
        self.fruits_seen = self.combo = self.flash = 0
        self.last_hit = -999

    @property
    def finished(self):
        return self.tick >= FPS * self.seconds

    def spawn(self):
        count = self.rng.randint(*self.spec.wave_size)
        bomb_slot = self.rng.randrange(count) if self.rng.random() < 0.62 else -1
        speed = self.spec.speed
        for slot in range(count):
            kind = 5 if slot == bomb_slot else self.rng.randrange(5)
            x = (slot + 0.5) * WIDTH / count + self.rng.uniform(-65, 65)
            vx = (WIDTH / 2 - x) * self.rng.uniform(0.18, 0.45) + self.rng.uniform(-100, 100)
            vy = self.rng.uniform(-650, -470) * speed
            self.items.append(Item(kind, x, HEIGHT + self.rng.uniform(26, 46), vx * speed, vy,
                                   self.rng.randrange(68, 126, 3), self.rng.uniform(-35, 35),
                                   self.rng.uniform(-69, 69) * speed, 520 * speed * speed))
            self.bombs_seen += int(kind == 5)
            self.fruits_seen += int(kind != 5)

    def mouse(self, event):
        if event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
            self.cursor = event.pos
            self.slicing = True
            self.trail = [(event.pos, self.tick)]
        elif event.type == pg.MOUSEMOTION:
            start = self.cursor
            self.cursor = event.pos
            if not self.slicing or start is None or start == event.pos:
                return
            self.trail.append((event.pos, self.tick))
            for item in self.items:
                if not item.resolved and FIELD.collidepoint(item.x, item.y):
                    if segment_distance(start, event.pos, item.x, item.y) <= item.size * 0.31:
                        self.cut(item)
        elif event.type == pg.MOUSEBUTTONUP and event.button == 1:
            self.slicing = False
        elif event.type == pg.WINDOWFOCUSLOST:
            self.slicing = False

    def cut(self, item):
        item.resolved = True
        if item.kind == 5:
            self.bombs_hit += 1
            self.score = max(0, self.score - 30)
            self.flash = 10
            self.combo = 0
        else:
            self.hits += 1
            self.combo = self.combo + 1 if self.tick - self.last_hit < 27 else 1
            self.last_hit = self.tick
            self.score += POINTS[item.kind] + min(8, (self.combo - 1) * 2)
        for index in range(13):
            angle = index * math.tau / 13 + self.fx_rng.random() * 0.4
            speed = self.fx_rng.uniform(45, 235)
            self.particles.append((item.x, item.y, math.cos(angle) * speed, math.sin(angle) * speed,
                                   self.fx_rng.randrange(13, 28), PALETTE[item.kind]))

    def step(self):
        if self.finished:
            return
        if self.tick >= self.wave_at and self.tick < (self.seconds - 3.2) * FPS:
            self.spawn()
            self.wave_at = self.tick + round(self.spec.interval * FPS)
        active = []
        for item in self.items:
            item.x += item.vx / FPS
            item.y += item.vy / FPS
            item.vy += item.gravity / FPS
            item.angle += item.spin / FPS
            if not item.resolved and item.y < HEIGHT + 70:
                active.append(item)
            elif not item.resolved and item.kind != 5:
                self.misses += 1
        self.items = active
        self.particles = [(x + vx / FPS, y + vy / FPS, vx, vy + 180 / FPS, ttl - 1, color)
                          for x, y, vx, vy, ttl, color in self.particles if ttl > 1]
        self.tick += 1
        self.flash = max(0, self.flash - 1)
        self.trail = [(p, t) for p, t in self.trail if self.tick - t <= 12]

    def draw(self, screen, *, collect_boxes=False, show_result=True):
        screen.blit(background(self.theme), (0, 0))
        screen.set_clip(FIELD)
        boxes = []
        for item in self.items:
            if item.resolved:
                continue
            image, bounds = transformed(item.kind, item.size, round(item.angle / 4) * 4)
            rect = image.get_rect(center=(round(item.x), round(item.y)))
            screen.blit(image, rect)
            visible = bounds.move(rect.x, rect.y).clip(FIELD)
            if collect_boxes and visible.width >= 9 and visible.height >= 9 and visible.height >= bounds.height * 0.18:
                boxes.append((item.kind, visible))
        for x, y, _, __, ttl, color in self.particles:
            pg.draw.circle(screen, color, (round(x), round(y)), max(1, ttl // 6))
        if len(self.trail) > 1:
            points = [p for p, _ in self.trail]
            pg.draw.lines(screen, '#3e9d88', False, points, 9)
            pg.draw.lines(screen, '#a1f1c4', False, points, 4)
            pg.draw.lines(screen, '#edffe0', False, points, 2)
        if self.cursor is not None:
            pg.draw.circle(screen, '#ecffce', self.cursor, 5, 1)
        if self.flash:
            pg.draw.rect(screen, '#eb8287', FIELD, max(1, self.flash // 2))
        screen.set_clip(None)
        self.draw_hud(screen)
        if self.finished and show_result:
            self.draw_result(screen)
        return boxes

    def draw_hud(self, screen):
        pg.draw.rect(screen, '#101c21', (0, 0, WIDTH, 58))
        pg.draw.line(screen, '#426061', (0, 57), (WIDTH, 57))
        pg.draw.circle(screen, '#d9efa6', (29, 28), 12)
        pg.draw.line(screen, '#35554e', (23, 34), (35, 22), 2)
        label(screen, 'ORCHARD RUSH', 21, '#e7eed5', 49, 17, True)
        for x, key, value in ((312, 'SCORE', str(self.score)), (451, 'SLICED', str(self.hits)),
                              (574, 'BOMBS HIT', str(self.bombs_hit)),
                              (716, self.difficulty.upper(), f'{max(0, math.ceil(self.seconds - self.tick / FPS)):02d}s')):
            label(screen, key, 11, '#92a9a6', x, 8, True)
            label(screen, value, 23, '#e9f4dd', x, 20, True)

    def draw_result(self, screen):
        panel = pg.Rect(212, 142, 424, 258)
        pg.draw.rect(screen, '#101b24', panel, border_radius=16)
        pg.draw.rect(screen, '#668780', panel, 1, border_radius=16)
        label(screen, 'ROUND COMPLETE', 16, '#b7d2aa', 246, 177, True)
        label(screen, f'{self.score} points', 47, '#e7f0d9', 244, 209, True)
        label(screen, f'{self.hits} sliced   {self.misses} missed   {self.bombs_hit} bombs hit', 18,
              '#aebfbd', 246, 286)
        label(screen, 'R  Play again     Esc  Exit', 16, '#a5c6af', 246, 348)

    def stats(self):
        return {'score': self.score, 'fruit_spawned': self.fruits_seen, 'fruit_cut': self.hits,
                'fruit_missed': self.fruits_seen - self.hits, 'bomb_spawned': self.bombs_seen,
                'bomb_hit': self.bombs_hit}


def play(args):
    pg.init()
    screen = pg.display.set_mode((WIDTH, HEIGHT))
    pg.display.set_caption('Orchard Rush')
    seed = args.seed
    game = Orchard(args.difficulty, args.theme, seed, args.seconds)
    clock = pg.time.Clock()
    started = False
    while True:
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                pg.quit()
                return
            if event.type == pg.KEYDOWN:
                if event.key == pg.K_SPACE:
                    started = True
                if event.key == pg.K_r and game.finished:
                    seed += 1
                    game = Orchard(args.difficulty, args.theme, seed, args.seconds)
            if started and not game.finished:
                game.mouse(event)
        if started:
            game.step()
        game.draw(screen)
        if not started:
            pg.draw.rect(screen, '#101b24', (182, 150, 484, 235), border_radius=17)
            pg.draw.rect(screen, '#668780', (182, 150, 484, 235), 1, border_radius=17)
            label(screen, 'Orchard Rush', 52, '#ebf1db', 221, 191, True)
            label(screen, 'Hold and drag to slice. Avoid the bombs.', 20, '#bdd0be', 224, 263)
            label(screen, 'Space  Start       Esc  Exit', 17, '#d3eeac', 224, 322, True)
        pg.display.flip()
        clock.tick(FPS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--difficulty', choices=DIFFICULTIES, default='normal')
    parser.add_argument('--theme', choices=THEMES, default='grove')
    parser.add_argument('--seed', type=int, default=195)
    parser.add_argument('--seconds', type=int, default=60)
    play(parser.parse_args())
