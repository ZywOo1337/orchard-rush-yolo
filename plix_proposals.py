"""Draft boxes for human review from fixed-view Plix screenshots.

The script writes a CSV and visual contact sheets. It does not create training
labels or decide whether a foreground object is intact.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
ANALYSIS_WIDTH = 640
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def load(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not open {path}")
    return image


def resize(image):
    height, width = image.shape[:2]
    return cv2.resize(image, (ANALYSIS_WIDTH, round(height * ANALYSIS_WIDTH / width)),
                      interpolation=cv2.INTER_AREA)


def estimate_background(paths):
    sample = np.linspace(0, len(paths) - 1, min(100, len(paths)), dtype=int)
    images = [resize(load(paths[index])) for index in sample]
    if any(image.shape != images[0].shape for image in images):
        raise ValueError("Each invocation requires one fixed game viewport aspect ratio.")
    return np.median(np.stack(images), axis=0).astype(np.uint8)


def hide_game_hud(mask):
    height, width = mask.shape
    mask[:round(height * .105), :round(width * .11)] = 0
    mask[:round(height * .118), round(width * .865):] = 0
    mask[round(height * .86):, round(width * .915):] = 0
    mask[:2] = mask[-2:] = 0
    mask[:, :2] = mask[:, -2:] = 0


def overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    width = min(ax + aw, bx + bw) - max(ax, bx)
    height = min(ay + ah, by + bh) - max(ay, by)
    return max(0, width) * max(0, height) / min(aw * ah, bw * bh)


def find_candidates(frame, background):
    smooth = cv2.GaussianBlur(frame, (3, 3), 0)
    static = cv2.GaussianBlur(background, (3, 3), 0)
    difference = cv2.absdiff(smooth, static)
    distance = difference.max(axis=2)
    foreground = np.uint8((distance >= 23) & (difference.sum(axis=2) >= 47)) * 255
    hide_game_hud(foreground)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, KERNEL, iterations=2)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, KERNEL, iterations=2)

    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_static = cv2.cvtColor(static, cv2.COLOR_BGR2GRAY).astype(np.float32)
    texture = gray - cv2.GaussianBlur(gray, (0, 0), 2)
    texture_static = gray_static - cv2.GaussianBlur(gray_static, (0, 0), 2)
    red = (cv2.inRange(hsv, (0, 112, 91), (9, 255, 255))
           | cv2.inRange(hsv, (169, 112, 91), (179, 255, 255)))
    blue = cv2.inRange(hsv, (84, 22, 21), (131, 255, 105))
    blue[distance < 19] = 0
    hide_game_hud(blue)
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, KERNEL, iterations=2)
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, KERNEL, iterations=2)
    rectangles = []
    for contour in cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, width, height = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if (19 <= width <= 63 and 18 <= height <= 63 and .57 < width / height < 1.64
                and area / (width * height) >= .53):
            pad = round(.093 * (width + height))
            surround = red[max(0, y - pad):y + height + pad, max(0, x - pad):x + width + pad]
            if cv2.countNonZero(surround) / surround.size >= .037:
                rectangles.append(("bomb_candidate", (x - pad, y - pad, width + 2 * pad, height + 2 * pad)))

    contours = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in contours:
        x, y, width, height = box = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        hull = cv2.contourArea(cv2.convexHull(contour))
        if (min(width, height) < 12 or area < 220 or width > 170 or height > 160
                or area / (width * height) < .32 or not hull or area / hull < .67
                or any(overlap(box, other) > .59 for _, other in rectangles)):
            continue
        local = contour - (x, y)
        interior = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(interior, [local], -1, 1, -1)
        interior = cv2.erode(interior, KERNEL).astype(bool)
        colors = hsv[y:y + height, x:x + width][interior]
        if not len(colors):
            continue
        hue, saturation, value = colors.T
        yellow = np.mean((15 <= hue) & (hue <= 44) & (saturation > 105) & (value > 140))
        if (min(width, height) < 25 or area < 450) and yellow < .55:
            continue
        bright_cyan = np.mean((hue >= 76) & (hue <= 112) & (value > 202))
        if bright_cyan > .29:
            continue
        base = texture_static[y:y + height, x:x + width][interior]
        seen = texture[y:y + height, x:x + width][interior]
        norms = np.linalg.norm(base) * np.linalg.norm(seen)
        if norms and np.dot(base, seen) / norms > .50:
            continue
        rectangles.append(("compact_candidate", box))
    return sorted(rectangles, key=lambda item: (item[1][1], item[1][0]))


def scaled_box(box, native, small):
    x, y, w, h = box
    sy, sx = (native.shape[i] / small.shape[i] for i in (0, 1))
    return (max(0, round(x * sx)), max(0, round(y * sy)),
            min(native.shape[1], round((x + w) * sx)),
            min(native.shape[0], round((y + h) * sy)))


def write_image(path, image):
    ok, payload = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Could not encode {path}")
    path.write_bytes(payload.tobytes())


def cards(output, images, per_page):
    columns = 8
    width, height = 144, 144
    for first in range(0, len(images), per_page):
        batch = images[first:first + per_page]
        canvas = np.full(((len(batch) + columns - 1) // columns * height, columns * width, 3), 19,
                         dtype=np.uint8)
        for i, (identifier, img, hint) in enumerate(batch):
            x, y = (i % columns) * width, (i // columns) * height
            ih, iw = img.shape[:2]
            scale = min((width - 10) / iw, (height - 24) / ih)
            sw, sh = max(1, round(iw * scale)), max(1, round(ih * scale))
            dx, dy = x + (width - sw) // 2, y + 20
            canvas[dy:dy + sh, dx:dx + sw] = cv2.resize(img, (sw, sh))
            tint = (105, 130, 245) if hint == "bomb_candidate" else (180, 229, 207)
            cv2.putText(canvas, str(identifier), (x + 7, y + 15), cv2.FONT_HERSHEY_SIMPLEX,
                        .48, tint, 1, cv2.LINE_AA)
        write_image(output / f"crops_{first // per_page + 1:02d}.jpg", canvas)


def prepare(images, output):
    paths = sorted(path for path in images.rglob("*") if path.suffix.lower() in IMAGE_TYPES)
    if not paths:
        raise FileNotFoundError(f"No screenshots found under {images}")
    background = estimate_background(paths)
    output.mkdir(parents=True, exist_ok=False)
    write_image(output / "background.png", background)
    rows, previews = [], []
    for path in paths:
        native = load(path)
        small = resize(native)
        for hint, box in find_candidates(small, background):
            x1, y1, x2, y2 = scaled_box(box, native, small)
            crop = native[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            identifier = len(rows) + 1
            rows.append((identifier, path.relative_to(images).as_posix(), x1, y1, x2, y2,
                         native.shape[1], native.shape[0], hint))
            previews.append((identifier, crop, hint))
    with (output / "proposals.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "file", "left", "top", "right", "bottom", "width", "height", "hint"))
        writer.writerows(rows)
    cards(output, previews, 64)
    print(f"{len(rows)} review proposals from {len(paths)} source frames.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Fixed-size cropped screenshots, possibly in subfolders")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.images, args.output)


if __name__ == "__main__":
    main()
