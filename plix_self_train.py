"""Closed-loop Plix screen capture, parabolic trajectory auto-labeling, and YOLO hot-reload self-training."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import mkdtemp, NamedTemporaryFile
import shutil
import sys
import time
from uuid import uuid4

import cv2
import numpy as np
import yaml

from bomb_verifier import (BombPatchVerifier, DEFAULT_GUARD_PROFILE, DEFAULT_WEIGHTS as VERIFIER_WEIGHTS,
                           GuardProfile, _mask_cleared_bombs, extract_square_patch, fruit_neighborhood_patch)
from screen_autoplay import (BOMB_LABELS, FRUIT_LABELS, MAX_TARGET_AGE, V1_WEIGHTS, V2_WEIGHTS,
                             _LatestInference, _RunStats, _check_swipe, _game_detections, avoids_controls,
                             canonical, prepare, read_labels, scale_cursor, screen_path)
from screen_overlay import DetectionOverlay
from screen_policy import KERNEL, WEAK_FRUIT_CONFIDENCE, ScreenSwipePlanner, center_of, pixel_bombs
from screen_region import FullscreenControl, LatestScreenCapture


ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_OFFLINE', 'true')
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'runs' / '.ultralytics'))
DATASET_V2 = ROOT / 'plix_dataset_v2'
SELF_TRAIN_ROOT = ROOT / 'runs' / 'self_train'
POOL = SELF_TRAIN_ROOT / 'verified_pool'
LEARNED_WEIGHTS = ROOT / 'weights' / 'plix_self_trained.pt'
LABEL_SIZE = (925, 520)


def detect_ui_state(frame):
    """Classify the main menu, Classic start button, active game, and round summary."""
    if min(frame.shape[:2]) >= 400:
        frame = frame[::2, ::2]
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # 仅在全屏纯白过场闪光（高亮度且全屏低饱和度）时判为 transition，避免把连击特效误判为过场而停刀。
    if float(hsv[:, :, 2].mean()) > 228.0 and float(hsv[:, :, 1].mean()) < 36.0:
        return 'transition'

    parchment = cv2.inRange(hsv, (12, 28, 162), (32, 168, 255))
    # Center parchment scroll on score summary screen ("- CONTINUE -" at bottom center):
    # require clean dark-wood side margins so yellow/orange fruit splatter never triggers false round end!
    cy1, cy2 = round(h * 0.20), round(h * 0.79)
    cx1, cx2 = round(w * 0.28), round(w * 0.72)
    center_scroll = float((parchment[cy1:cy2, cx1:cx2] > 0).mean())
    side_margin = float((parchment[cy1:cy2, :round(w * 0.18)] > 0).mean()) + float(
        (parchment[cy1:cy2, round(w * 0.82):] > 0).mean()
    )
    if center_scroll >= 0.54 and side_margin < 0.22:
        return 'continue'

    blue = cv2.inRange(hsv, (98, 125, 125), (126, 255, 255))
    top = slice(round(h * .18), round(h * .48))
    left_panel = (parchment[top, round(w * .14):round(w * .48)] > 0).mean()
    right_panel = (parchment[top, round(w * .60):round(w * .87)] > 0).mean()
    start_ring = (blue[round(h * .65):round(h * .87), round(w * .40):round(w * .60)] > 0).mean()
    if left_panel > .35 and right_panel > .35 and start_ring > .13:
        return 'classic_lobby'

    # Main menu: top-right PLAYER INFO parchment card + center blue CLASSIC ring
    iy1, iy2 = round(h * 0.09), round(h * 0.31)
    ix1, ix2 = round(w * 0.67), round(w * 0.97)
    topright_info = float((parchment[iy1:iy2, ix1:ix2] > 0).mean())
    ry1, ry2 = round(h * 0.36), round(h * 0.73)
    rx1, rx2 = round(w * 0.39), round(w * 0.61)
    classic_blue = float((blue[ry1:ry2, rx1:rx2] > 0).mean())
    if center_scroll < 0.18 and topright_info >= 0.27 and classic_blue >= 0.14:
        return 'main_menu'

    return 'gameplay'


@dataclass
class BufferedFrame:
    timestamp: float
    jpeg: np.ndarray
    detections: list  # (label, confidence, (x1, y1, x2, y2)) in LABEL_SIZE (925x520)

    def decode(self):
        return cv2.imdecode(self.jpeg, cv2.IMREAD_COLOR)


class EpisodeBuffer:
    """Ring buffer of clean 925x520 gameplay frames, model predictions, and executed swipes."""

    def __init__(self, max_frames=1400, min_interval=0.046):
        self.max_frames = max_frames
        self.min_interval = min_interval
        self.frames: list[BufferedFrame] = []
        self.swipes: list[tuple[float, float, tuple, tuple]] = []
        self._last_saved = 0.0

    def clear(self):
        self.frames.clear()
        self.swipes.clear()
        self._last_saved = 0.0

    def add_frame(self, timestamp, scaled_frame, raw_detections):
        if timestamp - self._last_saved < self.min_interval:
            return
        sh, sw = scaled_frame.shape[:2]
        lw, lh = LABEL_SIZE
        resized = (scaled_frame if (sw, sh) == LABEL_SIZE
                   else cv2.resize(scaled_frame, LABEL_SIZE, interpolation=cv2.INTER_AREA))
        ok, jpg = cv2.imencode('.jpg', resized, [cv2.IMWRITE_JPEG_QUALITY, 93])
        if not ok:
            return
        sx, sy = lw / sw, lh / sh
        mapped = [
            (canonical(d.label), float(d.confidence),
             (d.rect[0] * sx, d.rect[1] * sy, d.rect[2] * sx, d.rect[3] * sy))
            for d in raw_detections
        ]
        if len(self.frames) >= self.max_frames:
            self.frames.pop(0)
        self.frames.append(BufferedFrame(timestamp, jpg, mapped))
        self._last_saved = timestamp

    def add_swipe(self, timestamp, path, scaled_shape, *, end_timestamp=None):
        sh, sw = scaled_shape[:2]
        lw, lh = LABEL_SIZE
        sx, sy = lw / sw, lh / sh
        (x1, y1), (x2, y2) = path
        end_t = timestamp if end_timestamp is None else max(timestamp, end_timestamp)
        self.swipes.append((timestamp, end_t, (x1 * sx, y1 * sy), (x2 * sx, y2 * sy)))


def _hide_hud_mask(mask):
    h, w = mask.shape[:2]
    mask[:round(h * 0.115), :round(w * 0.14)] = 0
    mask[:round(h * 0.125), round(w * 0.84):] = 0
    mask[round(h * 0.85):, round(w * 0.90):] = 0
    mask[:3, :] = mask[-3:, :] = 0
    mask[:, :3] = mask[:, -3:] = 0


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1.0, area)


# Calibrated 5D appearance prototypes from plix_dataset_v2/images/train:
# (cos(2*H)*S, sin(2*H)*S, S_mean, V_mean, max_side_px / 100.0)
FRUIT_PROTOTYPES = {
    'banana': (0.354, 0.462, 0.615, 0.733, 0.950),
    'coconut': (0.562, 0.365, 0.670, 0.642, 0.840),
    'greenapple': (0.167, 0.634, 0.659, 0.853, 0.700),
    'kiwi': (0.496, 0.479, 0.695, 0.457, 0.620),
    'lemon': (0.335, 0.564, 0.659, 0.863, 0.710),
    'mango': (0.473, 0.368, 0.681, 0.789, 0.780),
    'orange': (0.563, 0.443, 0.723, 0.825, 0.710),
    'peach': (0.635, 0.279, 0.709, 0.778, 0.710),
    'pineapple': (0.403, 0.493, 0.688, 0.489, 1.390),
    'watermelon': (-0.004, 0.673, 0.688, 0.682, 1.055),
}


def _classify_fruit_appearance(frames_dict, nodes, weak_votes, valid_classes):
    """Fallback multi-frame HSV + size + aspect classifier for intact upward-tossed fruits missed by YOLO."""
    sample_nodes = nodes[::max(1, len(nodes) // 5)][:5]
    feats = []
    aspects = []
    for sn in sample_nodes:
        frame = frames_dict[sn.frame_idx]
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = sn.rect
        bw, bh = x2 - x1, y2 - y1
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        ix1 = max(0, round(cx - 0.32 * bw))
        iy1 = max(0, round(cy - 0.32 * bh))
        ix2 = min(fw, round(cx + 0.32 * bw))
        iy2 = min(fh, round(cy + 0.32 * bh))
        if ix2 - ix1 < 8 or iy2 - iy1 < 8:
            continue
        hsv = cv2.cvtColor(frame[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2HSV)
        ang = hsv[:, :, 0].astype(np.float64) * (2.0 * math.pi / 180.0)
        sat = hsv[:, :, 1].astype(np.float64) / 255.0
        val = hsv[:, :, 2].astype(np.float64) / 255.0
        feats.append((
            float((np.cos(ang) * sat).mean()),
            float((np.sin(ang) * sat).mean()),
            float(sat.mean()),
            float(val.mean()),
            float(max(bw, bh) / 100.0),
        ))
        aspects.append(max(bw, bh) / max(1.0, min(bw, bh)))
    if len(feats) < 3:
        return None
    med = np.median(np.array(feats, dtype=np.float64), axis=0)
    med_ar = float(np.median(aspects))
    weights = np.array([1.25, 1.25, 0.80, 1.05, 0.95], dtype=np.float64)
    scored = []
    for cls_name, proto in FRUIT_PROTOTYPES.items():
        if cls_name not in valid_classes:
            continue
        diff = (med - np.array(proto, dtype=np.float64)) * weights
        dist = float(np.sqrt(np.mean(diff ** 2)))
        if cls_name == 'banana':
            dist += 0.14 if med_ar < 1.24 else -0.04
        elif med_ar > 1.48 and cls_name not in ('banana', 'pineapple'):
            dist += 0.10
        # Reward consistent sub-threshold YOLO hints when present
        dist -= min(0.07, 0.18 * float(weak_votes.get(cls_name, 0.0)))
        scored.append((dist, cls_name))
    if len(scored) < 2:
        return None
    scored.sort()
    best_dist, best_cls = scored[0]
    second_dist, _ = scored[1]
    if best_dist <= 0.165 and (second_dist - best_dist) >= 0.038:
        return best_cls
    return None


def _extract_foreground_blobs(frame, background):
    """Detect intact moving objects on the fixed wooden board via background subtraction."""
    diff = cv2.absdiff(cv2.GaussianBlur(frame, (3, 3), 0), background)
    fg_raw = ((diff.max(axis=2) >= 25) & (diff.sum(axis=2) >= 52)).astype(np.uint8) * 255
    _hide_hud_mask(fg_raw)
    fg_ratio = float((fg_raw > 0).mean())
    # Skip frames covered by giant splatter / combo explosions
    if fg_ratio > 0.22:
        return None, (), fg_ratio

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Remove bright white/cyan mouse blade streaks; skip frames with an active elongated sword slash
    blade_streak = ((hsv[:, :, 2] > 224) & (hsv[:, :, 1] < 52)).astype(np.uint8) * 255
    _hide_hud_mask(blade_streak)
    for b_cnt in cv2.findContours(blade_streak, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        _, _, sw_w, sw_h = cv2.boundingRect(b_cnt)
        b_area = cv2.contourArea(b_cnt)
        if (max(sw_w, sw_h) >= 48 and b_area >= 110) or (
            max(sw_w, sw_h) >= 28 and b_area >= 68 and max(sw_w, sw_h) / max(1, min(sw_w, sw_h)) >= 1.75
        ):
            return None, (), fg_ratio
    fg = fg_raw.copy()
    fg[blade_streak > 0] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, KERNEL, iterations=2)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, KERNEL, iterations=2)

    blobs = []
    raw_diff_boxes = []
    for pb in pixel_bombs(frame):
        blobs.append(('bomb_hint', pb))

    for cnt in cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if min(bw, bh) >= 24 and area >= 460:
            raw_diff_boxes.append((float(x), float(y), float(x + bw), float(y + bh)))
        hull = cv2.contourArea(cv2.convexHull(cnt))
        if (min(bw, bh) < 28 or max(bw, bh) > 190 or area < 520
                or not 0.45 <= bw / max(1, bh) <= 2.25
                or area / max(1.0, bw * bh) < 0.36
                or hull <= 0 or area / hull < 0.68):
            continue
        rect = (float(x), float(y), float(x + bw), float(y + bh))
        if any(_iou(rect, existing) >= 0.50 for _, existing in blobs):
            continue
        blobs.append(('blob', rect))
    return blobs, raw_diff_boxes, fg_ratio


def _segment_point_dist(a, b, px, py):
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    t = max(0.0, min(1.0, ((px - a[0]) * dx + (py - a[1]) * dy) / l2)) if l2 > 1e-6 else 0.0
    return math.hypot(a[0] + t * dx - px, a[1] + t * dy - py)


@dataclass
class _CandidateNode:
    frame_idx: int
    timestamp: float
    rect: tuple
    yolo_label: str | None
    yolo_conf: float
    bomb_hint: bool


@dataclass
class _Trajectory:
    nodes: list[_CandidateNode] = field(default_factory=list)
    resolved_class: str | None = None
    rms_error: float = 999.0
    gravity_px_s2: float = 0.0


def _iter_parabolic_gap_boxes(intact_nodes, ax_fit, ay_fit, t0, episode, frames_dict, bg):
    """Interpolate verified parabolic boxes across 1-3 frame mid-flight dropouts (e.g. fruit passing over splatter)."""
    if ax_fit is None or ay_fit is None:
        return
    fh, fw = LABEL_SIZE[1], LABEL_SIZE[0]
    for n_a, n_b in zip(intact_nodes, intact_nodes[1:]):
        gap = n_b.frame_idx - n_a.frame_idx
        if not 1 < gap <= 4:
            continue
        wa, ha = n_a.rect[2] - n_a.rect[0], n_a.rect[3] - n_a.rect[1]
        wb, hb = n_b.rect[2] - n_b.rect[0], n_b.rect[3] - n_b.rect[1]
        dt_ab = max(1e-3, n_b.timestamp - n_a.timestamp)
        for g_idx in range(n_a.frame_idx + 1, n_b.frame_idx):
            gt = episode.frames[g_idx].timestamp
            alpha = max(0.0, min(1.0, (gt - n_a.timestamp) / dt_ab))
            gx = float(np.polyval(ax_fit, gt - t0))
            gy = float(np.polyval(ay_fit, gt - t0))
            gw = (1.0 - alpha) * wa + alpha * wb
            gh = (1.0 - alpha) * ha + alpha * hb
            x1, y1 = gx - 0.5 * gw, gy - 0.5 * gh
            x2, y2 = gx + 0.5 * gw, gy + 0.5 * gh
            ix1, iy1 = max(0, round(x1)), max(0, round(y1))
            ix2, iy2 = min(fw, round(x2)), min(fh, round(y2))
            if ix2 - ix1 < 20 or iy2 - iy1 < 20:
                continue
            patch_diff = cv2.absdiff(frames_dict[g_idx][iy1:iy2, ix1:ix2], bg[iy1:iy2, ix1:ix2])
            if float((patch_diff.max(axis=2) >= 22).mean()) >= 0.22:
                yield g_idx, (x1, y1, x2, y2)


# 【训练补充】在录屏或局间缓存中寻找可能的漏检，结合前后轨迹寻找训练候选。菜单 4 不运行此流程。
def mine_missed_frames(episode: EpisodeBuffer, class_names: list[str], verifier: BombPatchVerifier | None,
                       round_id: int, max_new_frames: int = 45):
    """Reconstruct parabolic trajectories, recover YOLO missed detections, and return clean labeled samples."""
    n_frames = len(episode.frames)
    if n_frames < 40:
        return [], {}, []

    # Decode frames once and estimate pure static wooden board background via temporal median
    decoded = [bf.decode() for bf in episode.frames]
    sample_idx = np.linspace(0, n_frames - 1, min(48, n_frames), dtype=int)
    bg = cv2.GaussianBlur(np.median(np.stack([decoded[i] for i in sample_idx], axis=0), axis=0).astype(np.uint8), (3, 3), 0)

    valid_class_set = set(class_names)
    per_frame_nodes: dict[int, list[_CandidateNode]] = {}
    per_frame_raw_diffs: dict[int, list[tuple]] = {}
    per_frame_bomb_priors: dict[int, list[tuple]] = defaultdict(list)
    clean_frame_flags: dict[int, bool] = {}

    for idx, (bf, frame) in enumerate(zip(episode.frames, decoded)):
        blobs, raw_diffs, fg_ratio = _extract_foreground_blobs(frame, bg)
        if blobs is None:
            clean_frame_flags[idx] = False
            per_frame_nodes[idx] = []
            per_frame_raw_diffs[idx] = []
            continue
        clean_frame_flags[idx] = True
        per_frame_raw_diffs[idx] = list(raw_diffs)

        for b_kind, brect in blobs:
            if b_kind == 'bomb_hint':
                per_frame_bomb_priors[idx].append(brect)
        for label, conf, yrect in bf.detections:
            if label in BOMB_LABELS and conf >= 0.11:
                per_frame_bomb_priors[idx].append(yrect)

        # Merge YOLO predictions and foreground blobs on this frame
        nodes = []
        used_blobs = set()
        for label, conf, yrect in sorted(bf.detections, key=lambda item: item[1], reverse=True):
            if conf < 0.14 or min(yrect[2] - yrect[0], yrect[3] - yrect[1]) < 22:
                continue
            mapped_label = 'bomb' if label in BOMB_LABELS else (label if label in valid_class_set else None)
            best_b = None
            best_ov = 0.30
            for b_i, (b_kind, brect) in enumerate(blobs):
                ov = _iou(yrect, brect)
                if ov > best_ov:
                    best_ov = ov
                    best_b = b_i
            bomb_hint = False
            rect = yrect
            if best_b is not None:
                used_blobs.add(best_b)
                bomb_hint = blobs[best_b][0] == 'bomb_hint'
                if conf < 0.38:
                    # Blend weak YOLO box with crisp foreground contour box
                    bx = blobs[best_b][1]
                    rect = tuple(0.5 * a + 0.5 * b for a, b in zip(yrect, bx))
            if conf >= 0.42 or best_b is not None:
                nodes.append(_CandidateNode(idx, bf.timestamp, rect, mapped_label, conf, bomb_hint))

        for b_i, (b_kind, brect) in enumerate(blobs):
            if b_i in used_blobs:
                continue
            if any(_iou(brect, existing.rect) >= 0.40 for existing in nodes):
                continue
            # Check sub-threshold weak YOLO hint overlapping this missed foreground blob
            weak_label, weak_conf = None, 0.0
            for label, conf, yrect in bf.detections:
                m_lbl = 'bomb' if label in BOMB_LABELS else (label if label in valid_class_set else None)
                if m_lbl and conf > weak_conf and _iou(brect, yrect) >= 0.32:
                    weak_label, weak_conf = m_lbl, conf
            nodes.append(_CandidateNode(idx, bf.timestamp, brect, weak_label, weak_conf, b_kind == 'bomb_hint'))
        per_frame_nodes[idx] = nodes

    # Link nodes across frames into continuous kinematic trajectories
    active_tracks: list[_Trajectory] = []
    finished_tracks: list[_Trajectory] = []
    for idx in range(n_frames):
        t_now = episode.frames[idx].timestamp
        still_alive = []
        for tr in active_tracks:
            if t_now - tr.nodes[-1].timestamp <= 0.16:
                still_alive.append(tr)
            else:
                finished_tracks.append(tr)
        active_tracks = still_alive

        obs = per_frame_nodes[idx]
        pairs = []
        for t_i, tr in enumerate(active_tracks):
            last = tr.nodes[-1]
            dt = max(1e-3, t_now - last.timestamp)
            lx, ly = center_of(last.rect)
            lw, lh = last.rect[2] - last.rect[0], last.rect[3] - last.rect[1]
            if len(tr.nodes) >= 2:
                prev = tr.nodes[-2]
                pdt = max(1e-3, last.timestamp - prev.timestamp)
                px, py = center_of(prev.rect)
                vx, vy = (lx - px) / pdt, (ly - py) / pdt + 0.5 * 980.0 * dt
            else:
                vx = vy = 0.0
            ex, ey = lx + vx * dt, ly + vy * dt
            for o_i, node in enumerate(obs):
                nx, ny = center_of(node.rect)
                nw, nh = node.rect[2] - node.rect[0], node.rect[3] - node.rect[1]
                scale_diff = abs(math.log(max(1.0, nw * nh) / max(1.0, lw * lh)))
                dist = math.hypot(nx - ex, ny - ey)
                limit = max(36.0, 0.65 * max(lw, lh, nw, nh) + 420.0 * dt)
                if dist <= limit and scale_diff < 0.85:
                    pairs.append((dist / limit + 0.35 * scale_diff, t_i, o_i))

        used_t, used_o = set(), set()
        for _, t_i, o_i in sorted(pairs):
            if t_i in used_t or o_i in used_o:
                continue
            active_tracks[t_i].nodes.append(obs[o_i])
            used_t.add(t_i)
            used_o.add(o_i)
        for o_i, node in enumerate(obs):
            if o_i not in used_o:
                active_tracks.append(_Trajectory([node]))
    finished_tracks.extend(active_tracks)

    # Normalize swipe tuples to (sw_start, sw_end, sw_a, sw_b)
    norm_swipes = [
        (sw[0], sw[0], sw[1], sw[2]) if len(sw) == 3 else sw
        for sw in episode.swipes
    ]
    episode_start_t = episode.frames[0].timestamp

    # Filter & truncate trajectories at swipe cuts, quarantine sliced fruit halves, and run two-pass classification!
    frames_dict = {i: decoded[i] for i in range(n_frames)}
    verified_by_frame: dict[int, list[tuple[str, tuple, float, bool]]] = defaultdict(list)
    known_bombs_by_frame: dict[int, list[tuple]] = defaultdict(list)
    for idx, priors in per_frame_bomb_priors.items():
        for br in priors:
            known_bombs_by_frame[idx].append(br)
    stats = Counter()
    unknown_by_frame = defaultdict(list)
    candidate_tracks = []

    for tr in finished_tracks:
        if not tr.nodes:
            continue
        # Reject & quarantine trajectories born mid-air near a recent swipe (flying sliced fruit halves!)
        first_node = tr.nodes[0]
        fcx, fcy = center_of(first_node.rect)
        born_from_swipe = first_node.timestamp > episode_start_t + 0.35 and any(
            -0.05 <= first_node.timestamp - sw_start <= 0.55
            and _segment_point_dist(sw_a, sw_b, fcx, fcy) <= 138.0
            for sw_start, sw_end, sw_a, sw_b in norm_swipes
        )
        if born_from_swipe:
            for n in tr.nodes:
                clean_frame_flags[n.frame_idx] = False
            stats['quarantined_sliced_halves'] += 1
            continue

        # 1. Permanently truncate BEFORE any mouse swipe contact, sudden area drop, or sideways velocity kick!
        intact_nodes = []
        recent_areas = []
        cut_at_idx = None
        for k_idx, node in enumerate(tr.nodes):
            cx, cy = center_of(node.rect)
            nw, nh = node.rect[2] - node.rect[0], node.rect[3] - node.rect[1]
            area = nw * nh
            radius = 0.62 * max(nw, nh) + 24.0
            sliced_by_mouse = any(
                node.timestamp >= sw_start - 0.04
                and _segment_point_dist(sw_a, sw_b, cx, cy) <= radius
                for sw_start, sw_end, sw_a, sw_b in norm_swipes
            )
            peak_area = max(recent_areas) if len(recent_areas) >= 3 else 0.0
            sudden_shrink = peak_area > 1250.0 and area < 0.70 * peak_area

            # Check abrupt horizontal velocity reversal (e.g. sliced half kicked sideways!)
            velocity_kick = False
            if len(intact_nodes) >= 4:
                n_prev2, n_prev1 = intact_nodes[-2], intact_nodes[-1]
                dt1 = max(1e-3, n_prev1.timestamp - n_prev2.timestamp)
                dt2 = max(1e-3, node.timestamp - n_prev1.timestamp)
                vx1 = (center_of(n_prev1.rect)[0] - center_of(n_prev2.rect)[0]) / dt1
                vx2 = (cx - center_of(n_prev1.rect)[0]) / dt2
                if abs(vx2 - vx1) > 460.0:
                    velocity_kick = True

            if sliced_by_mouse or sudden_shrink or velocity_kick:
                cut_at_idx = max(0, k_idx - 1)
                if intact_nodes:
                    intact_nodes.pop()
                break
            recent_areas.append(area)
            intact_nodes.append(node)

        if cut_at_idx is not None:
            for post_node in tr.nodes[cut_at_idx:]:
                clean_frame_flags[post_node.frame_idx] = False
        elif len(tr.nodes) >= 5:
            # Only quarantine post-disappearance frames if a real moving interior fruit track vanished mid-air!
            first_c = center_of(tr.nodes[0].rect)
            last_n = tr.nodes[-1]
            last_c = center_of(last_n.rect)
            tr_disp = max(math.hypot(center_of(n.rect)[0] - first_c[0], center_of(n.rect)[1] - first_c[1]) for n in tr.nodes)
            has_fruit_vote = any(n.yolo_label and n.yolo_label != 'bomb' and n.yolo_conf >= 0.22 for n in tr.nodes)
            has_bomb_cue = any(n.bomb_hint or (n.yolo_label == 'bomb' and n.yolo_conf >= 0.25) for n in tr.nodes)
            if (tr_disp >= 45.0 and has_fruit_vote and not has_bomb_cue
                    and 70.0 <= last_c[0] <= LABEL_SIZE[0] - 70.0
                    and 55.0 <= last_c[1] < LABEL_SIZE[1] * 0.70
                    and last_n.frame_idx < n_frames - 4):
                for q_idx in range(last_n.frame_idx + 1, min(n_frames, last_n.frame_idx + 8)):
                    clean_frame_flags[q_idx] = False

        if len(intact_nodes) < 5:
            continue
        t0 = intact_nodes[0].timestamp
        ts = np.array([n.timestamp - t0 for n in intact_nodes], dtype=np.float64)
        xs = np.array([center_of(n.rect)[0] for n in intact_nodes], dtype=np.float64)
        ys = np.array([center_of(n.rect)[1] for n in intact_nodes], dtype=np.float64)
        span_t = float(ts[-1] - ts[0])
        displacement = float(max(math.hypot(xs[k] - xs[0], ys[k] - ys[0]) for k in range(len(xs))))

        # Check if hovering giant pomegranate
        pome_votes = sum(n.yolo_conf for n in intact_nodes if n.yolo_label == 'pomegranate' and n.yolo_conf >= 0.38)
        is_pomegranate = (
            pome_votes >= 1.2
            and np.median([min(n.rect[2] - n.rect[0], n.rect[3] - n.rect[1]) for n in intact_nodes]) >= 95
        )

        ay_fit = None
        ax_fit = None
        rms = 0.0
        if not is_pomegranate:
            if span_t < 0.20 or displacement < 48.0:
                continue
            # Least-squares parabolic gravity check: x(t) = a + b*t, y(t) = c + d*t + 0.5*g*t^2
            ax_fit = np.polyfit(ts, xs, 1)
            ay_fit = np.polyfit(ts, ys, 2)
            g_est = float(2.0 * ay_fit[0])  # px / s^2 downward
            err_x = xs - np.polyval(ax_fit, ts)
            err_y = ys - np.polyval(ay_fit, ts)
            point_errs = np.sqrt(err_x ** 2 + err_y ** 2)
            rms = float(np.sqrt(np.mean(point_errs ** 2)))
            if not (340.0 <= g_est <= 2350.0 and rms <= 11.5 and float(np.max(point_errs)) <= 16.5):
                continue
            tr.rms_error = rms
            tr.gravity_px_s2 = g_est

            # Quarantine mid-air downward-spawned parabolic fragments (twin sliced banana/fruit halves!)
            vy_initial = float(ay_fit[1])
            upward_rise = float(ys[0] - np.min(ys))
            bomb_yolo_early = sum(1 for n in intact_nodes if n.yolo_label == 'bomb' and n.yolo_conf >= 0.26)
            bomb_hints_early = sum(1 for n in intact_nodes if n.bomb_hint)
            prev_unclean = any(
                not clean_frame_flags.get(j, True)
                for j in range(max(0, intact_nodes[0].frame_idx - 4), intact_nodes[0].frame_idx)
            )
            if (intact_nodes[0].timestamp > episode_start_t + 0.55
                    and not prev_unclean
                    and bomb_yolo_early == 0 and bomb_hints_early == 0
                    and (ys[0] < LABEL_SIZE[1] * 0.52 or vy_initial > -115.0 or upward_rise < 26.0)):
                for n in intact_nodes:
                    clean_frame_flags[n.frame_idx] = False
                stats['quarantined_sliced_halves'] += 1
                continue

        # Pass 1: Identify bomb trajectories first so Pass 2 can mask known neighbor bombs during CNN checks!
        if not is_pomegranate:
            bomb_yolo = sum(1 for n in intact_nodes if n.yolo_label == 'bomb' and n.yolo_conf >= 0.28)
            bomb_hints = sum(1 for n in intact_nodes if n.bomb_hint)
            raw_cnn_probs = []
            if verifier is not None and (bomb_yolo >= 1 or bomb_hints >= 1):
                sample_nodes = intact_nodes[::max(1, len(intact_nodes) // 5)][:5]
                patches = []
                for sn in sample_nodes:
                    sx1, sy1, sx2, sy2 = sn.rect
                    side = min(196, max(108, round(1.55 * max(sx2 - sx1, sy2 - sy1))))
                    patches.append(extract_square_patch(frames_dict[sn.frame_idx], (sx1 + sx2) / 2, (sy1 + sy2) / 2, side))
                raw_cnn_probs = verifier.predict_probs(patches)
            med_raw_cnn = float(np.median(raw_cnn_probs)) if raw_cnn_probs else 0.0
            if (bomb_yolo >= 2
                    or (bomb_hints >= 2 and (verifier is None or med_raw_cnn >= 0.45))
                    or (med_raw_cnn >= 0.70 and (bomb_hints >= 1 or bomb_yolo >= 1))):
                tr.resolved_class = 'bomb'
                stats['track_bomb'] += 1
                for node in intact_nodes:
                    known_bombs_by_frame[node.frame_idx].append(node.rect)
                    was_missed = node.yolo_label != 'bomb' or node.yolo_conf < 0.38
                    if was_missed:
                        stats['recovered_boxes'] += 1
                    verified_by_frame[node.frame_idx].append(('bomb', node.rect, node.yolo_conf, was_missed))
                for g_idx, grect in _iter_parabolic_gap_boxes(intact_nodes, ax_fit, ay_fit, t0, episode, frames_dict, bg):
                    known_bombs_by_frame[g_idx].append(grect)
                    stats['recovered_boxes'] += 1
                    verified_by_frame[g_idx].append(('bomb', grect, 0.0, True))
                continue

        candidate_tracks.append((tr, intact_nodes, is_pomegranate, ax_fit, ay_fit, t0, ys, rms))

    # Pass 2: Resolve pomegranates & intact fruits while masking out known neighbor bombs!
    for tr, intact_nodes, is_pomegranate, ax_fit, ay_fit, t0, ys, rms in candidate_tracks:
        if is_pomegranate:
            resolved = 'pomegranate'
        else:
            bomb_yolo = sum(1 for n in intact_nodes if n.yolo_label == 'bomb' and n.yolo_conf >= 0.28)
            bomb_hints = sum(1 for n in intact_nodes if n.bomb_hint)
            cnn_probs = []
            if verifier is not None:
                sample_nodes = intact_nodes[::max(1, len(intact_nodes) // 5)][:5]
                patches = []
                for sn in sample_nodes:
                    neighbor_bombs = [
                        br for br in known_bombs_by_frame.get(sn.frame_idx, ())
                        if _iou(br, sn.rect) < 0.25
                    ]
                    patches.append(
                        fruit_neighborhood_patch(
                            frames_dict[sn.frame_idx], sn.rect, scale=1.65, cleared_bombs=neighbor_bombs
                        )
                    )
                cnn_probs = verifier.predict_probs(patches)
            max_cnn = float(max(cnn_probs)) if cnn_probs else 0.0

            fruit_votes = Counter()
            weak_votes = Counter()
            strong_yolo_frames = 0
            for n in intact_nodes:
                if n.yolo_label and n.yolo_label != 'bomb':
                    if n.yolo_conf >= 0.11 and n.yolo_label != 'pomegranate':
                        weak_votes[n.yolo_label] += n.yolo_conf
                    if n.yolo_conf >= 0.16:
                        fruit_votes[n.yolo_label] += n.yolo_conf ** 1.3
                    if n.yolo_conf >= 0.30:
                        strong_yolo_frames += 1

            vy_initial = float(ay_fit[1])  # dy/dt at t=0 (negative = rising upward)
            upward_rise = float(ys[0] - np.min(ys))
            launched_upward = ys[0] >= LABEL_SIZE[1] * 0.48 and vy_initial <= -165.0 and upward_rise >= 38.0

            votes = fruit_votes.most_common(2)
            agreed = (votes and votes[0][1] >= 0.34
                      and (len(votes) == 1 or votes[0][1] >= 1.65 * votes[1][1]))
            min_strong = 1 if launched_upward else 2
            resolved = None
            if agreed and strong_yolo_frames >= min_strong and bomb_yolo == 0 and bomb_hints == 0 and max_cnn < 0.52:
                resolved = votes[0][0]
            elif (launched_upward and ys[0] >= LABEL_SIZE[1] * 0.56 and vy_initial <= -175.0
                  and upward_rise >= 44.0 and len(intact_nodes) >= 6 and rms <= 12.5
                  and bomb_yolo == 0 and bomb_hints == 0 and max_cnn < 0.24):
                resolved = _classify_fruit_appearance(frames_dict, intact_nodes, weak_votes, valid_class_set)
                if resolved is not None:
                    stats['appearance_recovered_tracks'] += 1

            if resolved is None:
                if launched_upward:
                    for node in intact_nodes:
                        unknown_by_frame[node.frame_idx].append(node.rect)
                    stats['unresolved_tracks'] += 1
                continue

        tr.resolved_class = resolved
        stats[f'track_{resolved}'] += 1
        for node in intact_nodes:
            was_missed = node.yolo_label != resolved or node.yolo_conf < 0.38
            if was_missed:
                stats['recovered_boxes'] += 1
            verified_by_frame[node.frame_idx].append((resolved, node.rect, node.yolo_conf, was_missed))
        if not is_pomegranate:
            for g_idx, grect in _iter_parabolic_gap_boxes(intact_nodes, ax_fit, ay_fit, t0, episode, frames_dict, bg):
                stats['recovered_boxes'] += 1
                verified_by_frame[g_idx].append((resolved, grect, 0.0, True))

    # Select high-value, 100%-resolved frames spaced >= 0.24s apart with strict Zero-Unlabeled-Bomb guard!
    candidates = []
    for idx, raw_items in verified_by_frame.items():
        if not clean_frame_flags.get(idx, False):
            continue
        # Deduplicate overlapping trajectory boxes on the same frame
        items = []
        for entry in sorted(raw_items, key=lambda x: (not x[3], x[2]), reverse=True):
            if any(_iou(entry[1], kept[1]) >= 0.28 for kept in items):
                continue
            items.append(entry)

        missed_here = sum(1 for _, _, _, was_missed in items if was_missed)
        if missed_here == 0:
            continue
        # 1. Ensure EVERY foreground node on this frame belongs to a verified trajectory (no partial labels!)
        raw_nodes = per_frame_nodes.get(idx, ())
        all_covered = all(
            any(_iou(rn.rect, v_rect) >= 0.42 for _, v_rect, _, _ in items)
            for rn in raw_nodes
        )
        if not all_covered:
            continue

        # 2. Zero-Unlabeled-Bomb Guard: every bomb prior (YOLO >= 0.11 or pixel_bombs) MUST carry a 'bomb' label!
        labeled_bombs = [v_rect for v_cls, v_rect, _, _ in items if v_cls == 'bomb']
        if any(
            not any(_iou(bp_rect, lb_rect) >= 0.35 for lb_rect in labeled_bombs)
            for bp_rect in per_frame_bomb_priors.get(idx, ())
        ):
            stats['rejected_unlabeled_bomb_frames'] += 1
            continue

        # 3. Scan any uncovered irregular foreground regions for bombs OR unlabeled opaque 3D fruits over splatter!
        uncovered_diffs = [
            rd_rect for rd_rect in per_frame_raw_diffs.get(idx, ())
            if not any(_iou(rd_rect, v_rect) >= 0.38 for _, v_rect, _, _ in items)
        ]
        if uncovered_diffs:
            if verifier is not None:
                masked_frame = _mask_cleared_bombs(frames_dict[idx], labeled_bombs) if labeled_bombs else frames_dict[idx]
                diff_patches = []
                for rx1, ry1, rx2, ry2 in uncovered_diffs:
                    rw, rh = rx2 - rx1, ry2 - ry1
                    side = min(215, max(112, round(1.35 * min(max(rw, rh), 160.0))))
                    diff_patches.append(extract_square_patch(masked_frame, 0.5 * (rx1 + rx2), 0.5 * (ry1 + ry2), side))
                    if max(rw, rh) > 175.0:
                        diff_patches.append(extract_square_patch(masked_frame, rx1 + 0.3 * rw, ry1 + 0.3 * rh, 140))
                        diff_patches.append(extract_square_patch(masked_frame, rx1 + 0.7 * rw, ry1 + 0.7 * rh, 140))
                if max(verifier.predict_probs(diff_patches), default=0.0) >= 0.42:
                    stats['rejected_unlabeled_bomb_frames'] += 1
                    continue

            # Check if an uncovered diff region hides a bright opaque 3D fruit core (distinct from translucent wall stain)
            hsv_f = cv2.cvtColor(frames_dict[idx], cv2.COLOR_BGR2HSV)
            bright_core = ((hsv_f[:, :, 2] >= 182) & (hsv_f[:, :, 1] >= 108)).astype(np.uint8) * 255
            _hide_hud_mask(bright_core)
            for _, (vx1, vy1, vx2, vy2), _, _ in items:
                bright_core[max(0, round(vy1) - 4):min(LABEL_SIZE[1], round(vy2) + 4),
                            max(0, round(vx1) - 4):min(LABEL_SIZE[0], round(vx2) + 4)] = 0
            bright_core = cv2.morphologyEx(bright_core, cv2.MORPH_OPEN, KERNEL, iterations=2)
            has_unlabeled_solid = False
            for c_cnt in cv2.findContours(bright_core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                _, _, cw, ch = cv2.boundingRect(c_cnt)
                c_area = cv2.contourArea(c_cnt)
                c_hull = cv2.contourArea(cv2.convexHull(c_cnt))
                if min(cw, ch) >= 28 and c_area >= 760 and 0.50 <= cw / max(1, ch) <= 2.0 and c_hull > 0 and c_area / c_hull >= 0.74:
                    has_unlabeled_solid = True
                    break
            if has_unlabeled_solid:
                stats['rejected_unlabeled_fruit_frames'] += 1
                continue

        value_score = missed_here * 2.0 + sum(max(0.0, 0.50 - conf) for _, _, conf, _ in items)
        candidates.append((value_score, idx, items))

    candidates.sort(key=lambda row: row[0], reverse=True)
    selected = []
    chosen_times = []
    for _, idx, items in candidates:
        t_s = episode.frames[idx].timestamp
        if any(abs(t_s - prev_t) < 0.24 for prev_t in chosen_times):
            continue
        chosen_times.append(t_s)
        selected.append((idx, frames_dict[idx], items))
        if len(selected) >= max_new_frames:
            break

    selected.sort(key=lambda row: row[0])
    review = []
    for index in sorted(unknown_by_frame):
        if len(review) >= min(16, max_new_frames) or not clean_frame_flags.get(index):
            continue
        if review and episode.frames[index].timestamp - episode.frames[review[-1][0]].timestamp < .35:
            continue
        review.append((index, frames_dict[index], unknown_by_frame[index]))
    stats['selected_frames'] = len(selected)
    stats['review_frames'] = len(review)
    return selected, dict(stats), review


def save_mined_samples_and_preview(selected, class_names, pool_dir: Path, preview_path: Path, round_id: int):
    """Write YOLO images/labels to the persistent self-training pool and render a visual contact sheet."""
    img_dir = pool_dir / 'images' / 'train'
    lbl_dir = pool_dir / 'labels' / 'train'
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    lw, lh = LABEL_SIZE
    saved_paths = []
    tiles = []
    tw, th = 308, 173

    batch_id = uuid4().hex[:10]
    for frame_idx, frame, items in selected:
        stem = f'self_r{round_id:02d}_f{frame_idx:05d}_{batch_id}'
        img_path = img_dir / f'{stem}.jpg'
        lbl_path = lbl_dir / f'{stem}.txt'

        ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if not ok:
            continue
        img_path.write_bytes(jpg.tobytes())

        lines = []
        vis = frame.copy()
        for cls_name, (x1, y1, x2, y2), conf, was_missed in items:
            x1, y1 = max(0.0, min(lw - 4.0, x1)), max(0.0, min(lh - 4.0, y1))
            x2, y2 = max(x1 + 4.0, min(float(lw), x2)), max(y1 + 4.0, min(float(lh), y2))
            cls_id = class_names.index(cls_name)
            cx, cy = (x1 + x2) / (2.0 * lw), (y1 + y2) / (2.0 * lh)
            bw, bh = (x2 - x1) / lw, (y2 - y1) / lh
            lines.append(f'{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n')

            color = (70, 70, 250) if cls_name == 'bomb' else ((0, 200, 255) if was_missed else (110, 230, 130))
            cv2.rectangle(vis, (round(x1), round(y1)), (round(x2), round(y2)), color, 2, cv2.LINE_AA)
            tag = f'NEW:{cls_name}' if was_missed else f'{cls_name} {conf:.2f}'
            cv2.putText(vis, tag, (max(4, round(x1)), max(18, round(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

        lbl_path.write_text(''.join(lines), encoding='utf-8')
        saved_paths.append(img_path)
        if len(tiles) < 16:
            tiles.append(cv2.resize(vis, (tw, th), interpolation=cv2.INTER_AREA))

    if tiles:
        cols = min(4, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        sheet = np.full((rows * th, cols * tw, 3), 24, dtype=np.uint8)
        for i, tile in enumerate(tiles):
            r, c = divmod(i, cols)
            sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode('.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            preview_path.write_bytes(buf.tobytes())
    return saved_paths


def save_for_review(items):
    if not items:
        return
    folder = SELF_TRAIN_ROOT / 'review' / uuid4().hex[:10]
    folder.mkdir(parents=True)
    proposals = {}
    for index, frame, boxes in items:
        name = f'frame_{index:05d}.jpg'
        ok, jpg = cv2.imencode('.jpg', frame)
        if ok:
            (folder / name).write_bytes(jpg.tobytes())
            proposals[name] = boxes
    (folder / 'unclassified_boxes.json').write_text(json.dumps(proposals, indent=2), encoding='utf-8')
    print(f'未能可靠分类的画面已送待复核：{folder}', flush=True)


def _eval_yolo(model_path: Path, data_yaml: Path, imgsz: int, device: str, split: str, output: Path):
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    res = model.val(data=str(data_yaml), split=split, imgsz=imgsz, batch=16 if device != 'cpu' else 4,
                    workers=0, device=device, plots=False, verbose=False, project=str(output),
                    name=split, exist_ok=True)
    box = res.box
    per_cls = {}
    for m_idx, cls_id in enumerate(box.ap_class_index):
        p, r, m50, m95 = box.class_result(m_idx)
        per_cls[res.names[int(cls_id)]] = {'precision': float(p), 'recall': float(r), 'map50': float(m50)}
    bomb_recall = per_cls.get('bomb', {}).get('recall', 0.0)
    fruit_recall = [value['recall'] for name, value in per_cls.items() if name != 'bomb']
    return {
        'precision': round(float(box.mp), 4),
        'recall': round(float(box.mr), 4),
        'map50': round(float(box.map50), 4),
        'bomb_recall': round(float(bomb_recall), 4),
        'fruit_recall': round(float(np.mean(fruit_recall)), 4) if fruit_recall else 0.0,
    }


def _label_file_has_class(lbl_path: Path, target_cls_id: int) -> bool:
    if not lbl_path.is_file():
        return False
    prefix = f'{target_cls_id} '
    return any(line.startswith(prefix) for line in lbl_path.read_text(encoding='utf-8').splitlines())


# 【训练补充】只用验证集判断是否采用新权重。约束炸弹召回率和 mAP50，并要求至少一项指标改善。
def passes_training_gate(active_baseline, candidate, *, initial_baseline=None):
    floor = active_baseline if initial_baseline is None else initial_baseline
    val_cand = candidate['val']
    val_base = active_baseline['val']
    val_floor = floor['val']
    # Gate strictly on val (keep test strictly for unbiased logging).
    # plix_dataset_v2 val has N=31 bombs (1 bomb = 0.0323 recall): allow at most 1 discrete bomb
    # fluctuation vs the original plix_v2.pt floor so multi-round training never drifts downward.
    bomb_safe = (
        val_cand['bomb_recall'] >= val_floor['bomb_recall'] - 0.035
        and val_cand['bomb_recall'] >= val_base['bomb_recall'] - 0.035
    )
    map_safe = val_cand['map50'] >= val_base['map50'] - 0.010
    improved = (
        val_cand['fruit_recall'] >= val_base['fruit_recall'] + 0.005
        or val_cand['map50'] >= val_base['map50'] + 0.004
    )
    return bomb_safe and map_safe and improved


def pending_pool_samples():
    history_path = SELF_TRAIN_ROOT / 'history.json'
    history = json.loads(history_path.read_text(encoding='utf-8')) if history_path.is_file() else []
    used = {name for record in history for name in record.get('mined_images', ())}
    return [path for path in (POOL / 'images' / 'train').glob('*.jpg') if path.name not in used
            and (POOL / 'labels' / 'train' / path.with_suffix('.txt').name).is_file()]


# 【训练补充】从 current_weights 继续微调。旧样本与新增样本一起使用，候选模型通过验证才发布。
def finetune_and_gate(current_weights: Path, new_img_paths: list[Path], round_id: int,
                      epochs: int, imgsz: int, device: str, baseline_metrics: dict | None,
                      publish_weights: Path):
    """Fine-tune YOLO11 on anchor dataset + mined frames, verify on locked val split, and return new weights if safe."""
    os.environ.setdefault('YOLO_OFFLINE', 'true')
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import USER_CONFIG_DIR

    # Keep local training independent of the plotting font CDN.
    arial = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts' / 'arial.ttf'
    cached_font = USER_CONFIG_DIR / 'Arial.ttf'
    if arial.is_file() and not cached_font.is_file():
        USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(arial, cached_font)

    names = (DATASET_V2 / 'classes.txt').read_text(encoding='utf-8-sig').splitlines()
    bomb_cls_id = names.index('bomb') if 'bomb' in names else -1
    pool_imgs = sorted((POOL / 'images' / 'train').glob('*.jpg'), key=lambda path: path.stat().st_mtime_ns)
    if len(pool_imgs) > 260:
        # Keep most recent 260 mined frames so training stays fast (~25-35s)
        pool_imgs = pool_imgs[-260:]
    anchor_imgs = sorted((DATASET_V2 / 'images' / 'train').glob('*.jpg'))

    SELF_TRAIN_ROOT.mkdir(parents=True, exist_ok=True)
    round_dir = Path(mkdtemp(prefix=f'round_{round_id:02d}_', dir=SELF_TRAIN_ROOT))
    new_set = {p.resolve() for p in new_img_paths}

    # Balance bomb ratio when mined pool is fruit-dominated, and oversample newly mined missed frames 2x
    pool_bomb_count = sum(
        1 for p in pool_imgs
        if bomb_cls_id >= 0 and _label_file_has_class(POOL / 'labels' / 'train' / f'{p.stem}.txt', bomb_cls_id)
    )
    balance_anchor_bombs = bomb_cls_id >= 0 and len(pool_imgs) >= 10 and pool_bomb_count < 0.28 * len(pool_imgs)

    train_lines = []
    for p in anchor_imgs:
        posix = p.resolve().as_posix()
        train_lines.append(posix)
        if balance_anchor_bombs and _label_file_has_class(DATASET_V2 / 'labels' / 'train' / f'{p.stem}.txt', bomb_cls_id):
            train_lines.append(posix)
    for p in pool_imgs:
        rp = p.resolve()
        train_lines.append(rp.as_posix())
        if rp in new_set:
            train_lines.append(rp.as_posix())

    train_txt = round_dir / 'train_images.txt'
    train_txt.write_text('\n'.join(train_lines) + '\n', encoding='utf-8')
    data_cfg = {
        'path': DATASET_V2.resolve().as_posix(),
        'train': train_txt.resolve().as_posix(),
        'val': (DATASET_V2 / 'images' / 'val').resolve().as_posix(),
        'test': (DATASET_V2 / 'images' / 'test').resolve().as_posix(),
        'names': dict(enumerate(names)),
    }
    data_yaml = round_dir / 'self_train_data.yaml'
    data_yaml.write_text(yaml.safe_dump(data_cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')

    floor_cache = SELF_TRAIN_ROOT / f'initial_baseline_{imgsz}.json'
    initial_baseline = None
    if floor_cache.is_file():
        try:
            initial_baseline = json.loads(floor_cache.read_text(encoding='utf-8'))
        except Exception:
            initial_baseline = None

    if baseline_metrics is None:
        print('正在评估当前模型在锁定验证集和测试集上的指标…', flush=True)
        baseline_metrics = {split: _eval_yolo(current_weights, data_yaml, imgsz, device, split, round_dir / 'current')
                            for split in ('val', 'test')}

    if initial_baseline is None:
        anchor_weights = V2_WEIGHTS if V2_WEIGHTS.is_file() else current_weights
        if anchor_weights.resolve() == current_weights.resolve():
            initial_baseline = baseline_metrics
        else:
            initial_baseline = {split: _eval_yolo(anchor_weights, data_yaml, imgsz, device, split, round_dir / 'floor')
                                for split in ('val', 'test')}
        floor_cache.write_text(json.dumps(initial_baseline, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    print(f'开始第 {round_id} 轮防遗忘微调（原训练集 {len(anchor_imgs)} 张 + 累计挖掘池 {len(pool_imgs)} 张，{epochs} 轮）…',
          flush=True)
    t0 = time.perf_counter()
    model = YOLO(str(current_weights.resolve()))
    model.train(
        data=str(data_yaml),
        project=str(round_dir),
        name='train',
        epochs=epochs,
        imgsz=imgsz,
        batch=16 if device != 'cpu' else 4,
        device=device,
        workers=0,
        optimizer='AdamW',
        lr0=0.00028,
        lrf=0.25,
        warmup_epochs=0.5,
        warmup_bias_lr=0.0005,
        freeze=10,
        mosaic=0.25,
        close_mosaic=1,
        save_period=1,
        hsv_h=0.010,
        hsv_s=0.20,
        hsv_v=0.20,
        fliplr=0.5,
        amp=(device != 'cpu'),
        plots=False,
        verbose=False,
    )
    elapsed_s = time.perf_counter() - t0
    weights_dir = round_dir / 'train' / 'weights'
    ckpt_candidates = []
    seen_digests = set()
    for ckpt in [weights_dir / 'best.pt', *sorted(weights_dir.glob('epoch*.pt')), weights_dir / 'last.pt']:
        if ckpt.is_file():
            digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
            if digest not in seen_digests:
                seen_digests.add(digest)
                ckpt_candidates.append(ckpt)

    # Select best checkpoint strictly on locked val split (never touch test during selection!)
    best_accepted = None
    best_fallback = None
    for idx_c, ckpt in enumerate(ckpt_candidates):
        val_m = _eval_yolo(ckpt, data_yaml, imgsz, device, 'val', round_dir / f'cand_val_{idx_c}')
        probe = {'val': val_m}
        score = val_m['fruit_recall'] + 0.65 * val_m['map50'] + 0.35 * val_m['bomb_recall']
        if passes_training_gate(baseline_metrics, probe, initial_baseline=initial_baseline):
            if best_accepted is None or score > best_accepted[0]:
                best_accepted = (score, ckpt, val_m)
        if best_fallback is None or score > best_fallback[0]:
            best_fallback = (score, ckpt, val_m)

    accepted = best_accepted is not None
    _, candidate_pt, chosen_val = best_accepted if accepted else best_fallback
    test_m = _eval_yolo(candidate_pt, data_yaml, imgsz, device, 'test', round_dir / 'candidate_test')
    cand_metrics = {'val': chosen_val, 'test': test_m}
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if accepted:
        from ultralytics.utils.torch_utils import strip_optimizer

        publish_weights.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=publish_weights.parent, suffix='.pt', delete=False) as file:
            temporary = Path(file.name)
        try:
            shutil.copy2(candidate_pt, temporary)
            strip_optimizer(str(temporary))
            temporary.replace(publish_weights)
        finally:
            temporary.unlink(missing_ok=True)

    record = {
        'round': round_id,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'new_mined_frames': len(new_img_paths),
        'mined_images': sorted(path.name for path in new_img_paths),
        'total_pool_frames': len(pool_imgs),
        'train_seconds': round(elapsed_s, 1),
        'initial_floor': initial_baseline,
        'baseline': baseline_metrics,
        'candidate': cand_metrics,
        'accepted': accepted,
        'checkpoint': str(candidate_pt),
        'published_checkpoint': str(publish_weights) if accepted else None,
    }
    hist_path = SELF_TRAIN_ROOT / 'history.json'
    history = json.loads(hist_path.read_text(encoding='utf-8')) if hist_path.is_file() else []
    history.append(record)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    print(
        f'微调完成（{elapsed_s:.1f}s）。验证集水果召回率 '
        f'{baseline_metrics["val"]["fruit_recall"]:.3f} → {cand_metrics["val"]["fruit_recall"]:.3f}，'
        f'验证集炸弹召回率 {baseline_metrics["val"]["bomb_recall"]:.3f} → {cand_metrics["val"]["bomb_recall"]:.3f}，'
        f'mAP@50 {baseline_metrics["val"]["map50"]:.3f} → {cand_metrics["val"]["map50"]:.3f} '
        f'（独立测试集水果召回率 {baseline_metrics["test"]["fruit_recall"]:.3f} → {cand_metrics["test"]["fruit_recall"]:.3f}，'
        f'炸弹召回率 {baseline_metrics["test"]["bomb_recall"]:.3f} → {cand_metrics["test"]["bomb_recall"]:.3f}）。'
        f'{"通过门控，新权重已发布至 " + publish_weights.name + "！" if accepted else "本轮未超门控，保留当前权重。"}',
        flush=True,
    )
    return accepted, cand_metrics if accepted else baseline_metrics


def run_offline_video_self_train(args):
    """Test and run one complete trajectory mining + YOLO fine-tuning cycle directly on an OBS MP4 video."""
    from autoplay import Detector

    video_path = args.offline_video.resolve()
    if not args.mine_only:
        with (DATASET_V2 / 'manifest.csv').open(encoding='utf-8-sig', newline='') as manifest:
            heldout = [float(row['time_s']) for row in csv.DictReader(manifest)
                       if Path(row['video']).name.casefold() == video_path.name.casefold()
                       and row['split'] in ('val', 'test')]
        if any(args.offline_start - 3 <= stamp <= args.offline_end + 3 for stamp in heldout):
            raise ValueError('This video interval is too close to ground-truth validation/test frames. '
                             'Choose another interval, or use --mine-only.')
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f'Cannot open video: {video_path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    start_f = int(args.offline_start * fps)
    end_f = int(args.offline_end * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    detector = Detector(args.weights.resolve(), args.device, args.imgsz, confidence=0.08)
    verifier = (BombPatchVerifier(args.verifier_weights.resolve(), detector.device)
                if not args.no_verifier and args.verifier_weights.is_file() else None)
    names = (DATASET_V2 / 'classes.txt').read_text(encoding='utf-8-sig').splitlines()

    episode = EpisodeBuffer(max_frames=2000, min_interval=0.045)
    step = max(1, round(fps / 20.0))
    cached_board = None
    from screen_region import detect_game_board
    print(f'正在从视频 {video_path.name} [{args.offline_start}s - {args.offline_end}s] 模拟抓屏采集…', flush=True)
    for f_idx in range(start_f, end_f):
        if (f_idx - start_f) % step:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        if cached_board is None:
            cached_board = detect_game_board(frame)
        if cached_board is None:
            continue
        bx, by, bw, bh = cached_board
        frame = frame[by:by + bh, bx:bx + bw]
        scaled = prepare(frame)
        if detect_ui_state(scaled) != 'gameplay':
            continue
        dets = detector.detect(scaled)
        episode.add_frame(f_idx / fps, scaled, dets)
    cap.release()

    print(f'共采集有效对局帧 {len(episode.frames)} 张，正在通过抛物线轨迹与背景差分自动挖掘漏识别目标…', flush=True)
    selected, m_stats, review = mine_missed_frames(episode, names, verifier, round_id=1,
                                                 max_new_frames=args.max_mined_per_round)
    print(f'轨迹挖掘统计：{m_stats}', flush=True)
    save_for_review(review)
    if not selected:
        print('本段视频未发现足够的全新漏检样本，无需更新。', flush=True)
        return
    pool = SELF_TRAIN_ROOT / 'offline_preview_pool' if args.mine_only else POOL
    preview = SELF_TRAIN_ROOT / f'offline_mined_preview_{uuid4().hex[:8]}.jpg'
    saved = save_mined_samples_and_preview(selected, names, pool, preview, round_id=1)
    print(f'已保存 {len(saved)} 张自动补框漏检样本，可视化预览图：{preview}', flush=True)
    if not args.mine_only:
        queued = pending_pool_samples()
        if len(queued) >= 4:
            finetune_and_gate(args.weights.resolve(), queued, 1, args.epochs, 512, detector.device, None,
                              args.learned_weights.resolve())
        else:
            print(f'已有 {len(queued)} 张待训练样本，达到 4 张后自动训练。', flush=True)


def run_live_loop(args):
    """Live Plix screen self-evolving loop: play (or observe) -> auto-mine missed fruits -> GPU fine-tune -> hot-reload -> auto-restart."""
    from autoplay import Detector

    if not args.weights.is_file():
        raise FileNotFoundError(f'Missing weights: {args.weights}')

    cv2.setNumThreads(2)
    # Match the regular player's inference floor while collecting in the live game.
    detector = Detector(args.weights.resolve(), args.device, args.imgsz, confidence=WEAK_FRUIT_CONFIDENCE)
    detector.warm_screen()

    verifier = None
    if not args.no_verifier and args.verifier_weights.is_file():
        profile = None
        if args.guard_profile.is_file():
            try:
                profile = GuardProfile.load(args.guard_profile, args.verifier_weights)
            except Exception:
                profile = None
        verifier = BombPatchVerifier(args.verifier_weights.resolve(), detector.device, guard_profile=profile)

    names = (DATASET_V2 / 'classes.txt').read_text(encoding='utf-8-sig').splitlines()
    episode = EpisodeBuffer(max_frames=1600, min_interval=0.046)
    planner = ScreenSwipePlanner(bomb_verifier=verifier)
    stats = _RunStats()

    baseline_val = None
    train_round = 0
    rounds_since_train = 0
    in_active_round = False
    last_ui_action = 0.0
    guard_seconds = 0.007
    last_capture = 0.0
    last_region = None
    episode_region = None
    previous_ui_state = None
    pending_frame = None
    last_archived = 0.0
    swipes = 0

    mode_desc = '纯观察学习模式（不移动鼠标，你手动玩）' if args.observe_only else '全自动挂机进化模式（自动切果 + 局末自动训练热更新 + 自动点 CONTINUE 重开）'
    print(f'已加载 {args.weights.name} | 当前模式：{mode_desc}', flush=True)
    print('打开 Plix 水果忍者页面并保持在前台，按 F8 启动或暂停自训练循环！', flush=True)

    overlay = DetectionOverlay(not args.no_overlay)
    capture = LatestScreenCapture(with_overlay=None if args.no_overlay else overlay)
    inference = _LatestInference(capture, detector.detect)
    with (FullscreenControl() as screen, overlay, capture, inference,
          ThreadPoolExecutor(max_workers=1, thread_name_prefix='Plix archive') as archive):
        while args.max_rounds is None or train_round < args.max_rounds:
            screen.poll()
            region = screen.region if screen.armed else None
            if region is not None and not region.board_locked:
                screen.pause('未锁定棋盘，已暂停采集。露出完整游戏画面后按 F8 重试。')
                region = None
            capture.select(region)
            inference.select(region)
            if region is not last_region:
                overlay.hide()
                planner = ScreenSwipePlanner(bomb_verifier=verifier)
                last_capture = 0.0
                previous_ui_state = None
                last_region = region
            if region is None:
                time.sleep(0.025)
                continue
            if region != episode_region:
                if pending_frame is not None:
                    pending_frame.result()
                    pending_frame = None
                episode.clear()
                last_archived = 0.0
                in_active_round = False
                rounds_since_train = 0
                episode_region = region

            sample = inference.latest(after=last_capture, timeout=0.030)
            if sample is None:
                continue
            screen.poll()
            if screen.region is not region or not screen.armed:
                continue
            captured = last_capture = sample.captured_at
            scaled = sample.pixels
            source_shape = sample.source_shape
            ui_state = detect_ui_state(scaled)
            stable_state = ui_state == previous_ui_state
            previous_ui_state = ui_state

            # Between-round state: trigger self-training when enough gameplay frames have been collected!
            if ui_state in ('continue', 'main_menu', 'classic_lobby'):
                overlay.hide()
                if not stable_state:
                    continue
                if pending_frame is not None:
                    pending_frame.result()
                    pending_frame = None
                if in_active_round:
                    rounds_since_train += 1
                    in_active_round = False
                    planner = ScreenSwipePlanner(bomb_verifier=verifier)

                ready_to_train = (
                    len(episode.frames) >= args.min_train_frames
                    and rounds_since_train >= max(1, args.train_every_rounds)
                )
                if ready_to_train:
                    inference.select(None)
                    capture.select(None)
                    if not inference.wait_idle(timeout=2.0):
                        continue
                    train_round += 1
                    print(f'第 {train_round} 轮自训练，已暂停截图。缓存 {len(episode.frames)} 帧。', flush=True)
                    selected, m_stats, review = mine_missed_frames(
                        episode, names, verifier, round_id=train_round, max_new_frames=args.max_mined_per_round
                    )
                    episode.clear()
                    rounds_since_train = 0
                    print(f'自动轨迹补框统计：{m_stats}', flush=True)
                    save_for_review(review)

                    if selected:
                        preview = SELF_TRAIN_ROOT / f'round_{train_round:02d}_mined_{uuid4().hex[:8]}.jpg'
                        saved = save_mined_samples_and_preview(
                            selected, names, POOL, preview, round_id=train_round
                        )
                        print(f'新增 {len(saved)} 张漏识别修复样本（预览拼图：{preview.name}）。', flush=True)
                    queued = pending_pool_samples()
                    if not args.mine_only and len(queued) >= 4:
                        updated, baseline_val = finetune_and_gate(
                            args.weights.resolve(), queued, train_round, args.epochs, 512,
                            detector.device, baseline_val, args.learned_weights.resolve()
                        )
                        if updated:
                            # Hot-swap upgraded detector weights into the live background inference thread!
                            args.weights = args.learned_weights.resolve()
                            detector = Detector(args.weights, args.device, args.imgsz, confidence=WEAK_FRUIT_CONFIDENCE)
                            detector.warm_screen()
                            inference.replace_detector(detector.detect)
                            print(f'已热加载第 {train_round} 轮新权重 {args.weights.name}！', flush=True)
                    else:
                        print(f'累计 {len(queued)} 张待训练样本，继续采集下一局。', flush=True)

                    # Re-arm capture & check window still active before auto-restarting
                    screen.poll()
                    last_capture = time.perf_counter()
                    last_ui_action = 0.0
                    continue

                # Auto-restart next round (click "- CONTINUE -" or slice blue "CLASSIC" watermelon ring!)
                now = time.perf_counter()
                if not args.observe_only and now - last_ui_action >= 1.35:
                    sh, sw = scaled.shape[:2]
                    if ui_state == 'continue':
                        pt = screen_path(((round(sw * 0.50), round(sh * 0.915)),), scaled.shape, source_shape)[0]
                        if screen.click(pt, expected_region=region):
                            print('已自动点击 - CONTINUE - 返回主菜单。', flush=True)
                            last_ui_action = now
                    else:
                        ring_y = .55 if ui_state == 'main_menu' else .75
                        ring_swipe = ((round(sw * .37), round(sh * ring_y)), (round(sw * .63), round(sh * ring_y)))
                        pts = screen_path(ring_swipe, scaled.shape, source_shape)
                        if screen.swipe(*pts, expected_region=region, steps=9, step_ms=16):
                            print('已划过 CLASSIC。' if ui_state == 'main_menu' else '已划过 START GAME。', flush=True)
                            last_ui_action = now + 0.6
                time.sleep(0.04)
                continue

            if ui_state == 'transition':
                overlay.hide()
                time.sleep(0.03)
                continue

            # Active gameplay!
            in_active_round = True
            # Store training frames in the background, with no backlog during a busy round.
            if captured - last_archived >= episode.min_interval and (pending_frame is None or pending_frame.done()):
                if pending_frame is not None:
                    pending_frame.result()
                pending_frame = archive.submit(episode.add_frame, captured, scaled, sample.detections)
                last_archived = captured

            boxes = _game_detections(sample.detections, args.fruit, args.bombs, scaled)
            overlay.show(region, scaled.shape, boxes, captured)
            stats.capture_ms.append(sample.capture_ms)
            stats.inference_ms.append(sample.inference_ms)

            if args.observe_only:
                stats.report(boxes, swipes)
                continue

            if time.perf_counter() - captured > MAX_TARGET_AGE:
                stats.actions['识别结果过期'] += 1
                stats.report(boxes, swipes)
                continue

            tick = round(captured * 60)
            lead_seconds = time.perf_counter() - captured + guard_seconds + stats.midpoint_seconds
            lead = min(MAX_TARGET_AGE * 60, max(1.0, lead_seconds * 60))
            raw_cursor = screen.local_cursor()
            cursor = scale_cursor(raw_cursor, source_shape, scaled.shape)

            def accepts_path(start, end):
                points = screen_path((start, end), scaled.shape, source_shape)
                return (all(region.owns_local_point(point) for point in points)
                        and avoids_controls(start, end, scaled.shape))

            target = planner.plan(boxes, tick, scaled.shape, frame=scaled, lead_ticks=lead,
                                  cursor=cursor, accept_path=accepts_path)
            if target is None:
                stats.record_wait(planner, boxes)
            elif cursor is not None:
                stats.actions['规划'] += 1
                approved, guard_seconds = _check_swipe(
                    capture, planner, target, cursor, captured, guard_seconds, stats, accepts_path, verifier,
                    fallback_frame=scaled,
                )
                if approved is not None:
                    refreshed, drag_start = approved
                    planner.apply_refreshed_path(target, refreshed)
                    # 自训练模式同样只执行在最新避弹复查帧中通过检查的连切。
                    burst = planner.approved_burst
                    if burst is not None:
                        chain_pts = screen_path(burst, scaled.shape, source_shape)
                        executed = screen.swipe_chain(chain_pts, expected_region=region)
                        strokes = len(burst) - 1
                    else:
                        path = screen_path(refreshed, scaled.shape, source_shape)
                        executed = screen.swipe(*path, expected_region=region)
                        strokes = 1
                    if executed:
                        impact = stats.record_midpoint(screen, drag_start, strokes)
                        planner.confirm_swipe(refreshed, tick, strokes=strokes, impact_tick=impact)
                        drag_end = time.perf_counter()
                        if burst is not None:
                            for seg_a, seg_b in zip(burst, burst[1:]):
                                episode.add_swipe(
                                    min(captured, drag_start), (seg_a, seg_b), scaled.shape, end_timestamp=drag_end
                                )
                            stats.actions['石榴连切'] += strokes
                        else:
                            episode.add_swipe(min(captured, drag_start), refreshed, scaled.shape, end_timestamp=drag_end)
                        swipes += strokes
                        stats.swipe_ms.append((drag_end - drag_start) * 1000)
                    else:
                        stats.actions['鼠标未执行'] += 1
            stats.report(boxes, swipes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, help='Starting Plix weights')
    parser.add_argument('--learned-weights', type=Path, default=LEARNED_WEIGHTS,
                        help='Separate checkpoint for models that pass the validation gate')
    parser.add_argument('--imgsz', type=int, default=576)
    parser.add_argument('--device')
    parser.add_argument('--observe-only', action='store_true',
                        help='Watch human gameplay and self-train without moving or clicking the mouse')
    parser.add_argument('--train-every-rounds', type=int, default=1,
                        help='Trigger a GPU fine-tuning cycle every N completed rounds')
    parser.add_argument('--min-train-frames', type=int, default=240,
                        help='Minimum buffered gameplay frames (~12s at 20Hz) before triggering training')
    parser.add_argument('--max-mined-per-round', type=int, default=40,
                        help='Maximum newly auto-labeled missed frames added per training cycle')
    parser.add_argument('--epochs', type=int, default=4, help='Fine-tuning epochs per self-training cycle')
    parser.add_argument('--max-rounds', type=int, help='Optional limit on number of self-training cycles')
    parser.add_argument('--fruit', type=read_labels, default=set(FRUIT_LABELS))
    parser.add_argument('--bombs', type=read_labels, default=set(BOMB_LABELS))
    parser.add_argument('--verifier-weights', type=Path, default=VERIFIER_WEIGHTS)
    parser.add_argument('--guard-profile', type=Path, default=DEFAULT_GUARD_PROFILE)
    parser.add_argument('--no-verifier', action='store_true')
    parser.add_argument('--no-overlay', action='store_true', help='Hide the on-screen detection boxes')
    parser.add_argument('--offline-video', type=Path, help='Run offline self-training test on an MP4 recording')
    parser.add_argument('--offline-start', type=float, default=6.0)
    parser.add_argument('--offline-end', type=float, default=42.0)
    parser.add_argument('--mine-only', action='store_true', help='Only test trajectory mining without fine-tuning')
    parser.add_argument('--train-pending', action='store_true', help='Train on unprocessed samples already collected')
    args = parser.parse_args()

    if args.learned_weights.resolve() in (V1_WEIGHTS.resolve(), V2_WEIGHTS.resolve()):
        parser.error('--learned-weights must point to a separate checkpoint from the supplied model')
    args.weights = args.weights or (args.learned_weights if args.learned_weights.is_file() else
                                    V2_WEIGHTS if V2_WEIGHTS.is_file() else V1_WEIGHTS)
    limits = (args.imgsz, args.epochs, args.min_train_frames, args.max_mined_per_round, args.train_every_rounds)
    if min(limits) <= 0 or (args.max_rounds is not None and args.max_rounds <= 0):
        parser.error('Image size, training rounds, and frame limits must be positive.')
    if args.offline_video and not 0 <= args.offline_start < args.offline_end < math.inf:
        parser.error('Use a valid offline start and end time.')
    if args.train_pending and (args.offline_video or args.mine_only):
        parser.error('--train-pending cannot be used with --offline-video or --mine-only')
    if args.offline_video is None and not args.train_pending and sys.platform != 'win32':
        parser.error('Live screen capture requires Windows.')

    try:
        if args.train_pending:
            import torch

            queued = pending_pool_samples()
            if len(queued) >= 4:
                device = args.device or ('0' if torch.cuda.is_available() else 'cpu')
                finetune_and_gate(args.weights.resolve(), queued, 1, args.epochs, 512, device, None,
                                  args.learned_weights.resolve())
            else:
                print(f'已有 {len(queued)} 张待训练样本，达到 4 张后可以训练。', flush=True)
        elif args.offline_video is not None:
            run_offline_video_self_train(args)
        else:
            run_live_loop(args)
    except KeyboardInterrupt:
        print('\n已退出自训练循环。', flush=True)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
