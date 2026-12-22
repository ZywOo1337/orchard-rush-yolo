"""Lightweight PyTorch CNN patch verifier to detect full or partially-occluded Plix bombs."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math

import cv2
import numpy as np
import torch
from torch import nn


PATCH_SIZE = 64
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / 'weights' / 'bomb_verifier.pt'
DEFAULT_GUARD_PROFILE = Path(__file__).resolve().parent / 'results' / 'plix_bomb_guard_profile.json'


@dataclass(frozen=True)
class GuardProfile:
    side: int
    threshold: float

    def __post_init__(self):
        if type(self.side) is not int or not 32 <= self.side <= 200 or not 0.0 < self.threshold <= 1.0:
            raise ValueError('Invalid bomb guard patch size or threshold.')

    @classmethod
    def load(cls, path, weights):
        data = json.loads(path.read_text(encoding='utf-8'))
        if data['weights_sha256'] != hashlib.sha256(weights.read_bytes()).hexdigest():
            raise ValueError('The bomb guard profile belongs to different verifier weights.')
        return cls(**data['profile'])


class _ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class BombPatchNet(nn.Module):
    """Compact 4-stage CNN with Avg+Max dual pooling to preserve partially-occluded bomb cues."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            _ConvBlock(3, 24, stride=2),   # 32x32
            _ConvBlock(24, 48, stride=1),
            _ConvBlock(48, 48, stride=2),  # 16x16
            _ConvBlock(48, 96, stride=1),
            _ConvBlock(96, 96, stride=2),  # 8x8
            _ConvBlock(96, 128, stride=2), # 4x4
        )
        self.head = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        feat = self.features(x)
        avg_p = feat.mean(dim=(2, 3))
        max_p = feat.amax(dim=(2, 3))
        pooled = torch.cat((avg_p, max_p), dim=1)
        return self.head(pooled).squeeze(-1)


def extract_square_patch(frame, cx, cy, side, out_size=PATCH_SIZE):
    """Extract a border-replicated square BGR patch centered at (cx, cy) and resize to out_size."""
    height, width = frame.shape[:2]
    half = max(16, round(side / 2))
    cx_i, cy_i = round(cx), round(cy)
    x1, y1 = cx_i - half, cy_i - half
    x2, y2 = cx_i + half, cy_i + half

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - width)
    pad_bottom = max(0, y2 - height)

    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(width, x2), min(height, y2)
    if sx2 <= sx1 or sy2 <= sy1:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)

    crop = frame[sy1:sy2, sx1:sx2]
    if pad_left or pad_top or pad_right or pad_bottom:
        crop = cv2.copyMakeBorder(
            crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REPLICATE
        )
    interp = cv2.INTER_AREA if crop.shape[0] >= out_size else cv2.INTER_LINEAR
    return cv2.resize(crop, (out_size, out_size), interpolation=interp)


def _path_patch_bounds(path, extra_half=112):
    (x1, y1), (x2, y2) = path
    return (
        min(x1, x2) - extra_half,
        min(y1, y2) - extra_half,
        max(x1, x2) + extra_half,
        max(y1, y2) + extra_half,
    )


def _mask_cleared_bombs(frame, cleared_bombs, protected_path=None, corridor_radius=18.0, *, roi_bounds=None,
                        wood_bgr=None):
    """Neutralize already-tracked, geometrically-cleared bombs outside the active blade corridor."""
    if not cleared_bombs:
        return frame
    height, width = frame.shape[:2]
    relevant = []
    for bx1, by1, bx2, by2 in cleared_bombs:
        x1 = max(0, math.floor(bx1 - 5))
        y1 = max(0, math.floor(by1 - 5))
        x2 = min(width, math.ceil(bx2 + 5))
        y2 = min(height, math.ceil(by2 + 5))
        if x2 <= x1 or y2 <= y1:
            continue
        if roi_bounds is not None and (x2 <= roi_bounds[0] or x1 >= roi_bounds[2]
                                       or y2 <= roi_bounds[1] or y1 >= roi_bounds[3]):
            continue
        relevant.append((x1, y1, x2, y2))
    if not relevant:
        return frame

    if wood_bgr is None:
        wood_bgr = np.median(frame[::24, ::24].reshape(-1, 3), axis=0).astype(np.uint8)
    masked = frame.copy()
    for x1, y1, x2, y2 in relevant:
        if protected_path is None:
            masked[y1:y2, x1:x2] = wood_bgr
            continue
        (ax, ay), (px, py) = protected_path
        dx, dy = px - ax, py - ay
        l2 = dx * dx + dy * dy
        yy, xx = np.mgrid[y1:y2, x1:x2]
        if l2 <= 1e-9:
            dist_sq = (xx - ax) ** 2 + (yy - ay) ** 2
        else:
            t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / l2, 0.0, 1.0)
            dist_sq = (ax + t * dx - xx) ** 2 + (ay + t * dy - yy) ** 2
        outside_corridor = dist_sq >= (corridor_radius * corridor_radius)
        roi = masked[y1:y2, x1:x2]
        roi[outside_corridor] = wood_bgr
    return masked


def fruit_neighborhood_patch(frame, rect, scale=2.15, out_size=PATCH_SIZE, *, cleared_bombs=()):
    """Crop the neighborhood around a candidate fruit box to check for untracked overlapping bombs."""
    x1, y1, x2, y2 = rect
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = min(225, max(112, round(scale * max(x2 - x1, y2 - y1))))
    half = side * 0.5 + 2
    source = (
        _mask_cleared_bombs(frame, cleared_bombs, roi_bounds=(cx - half, cy - half, cx + half, cy + half))
        if cleared_bombs else frame
    )
    return extract_square_patch(source, cx, cy, side, out_size=out_size)


def swipe_corridor_patches(frame, path, out_size=PATCH_SIZE):
    """Extract 2-3 square patches tightly covering the blade start, midpoint, and long-drag endpoint."""
    (x1, y1), (x2, y2) = path
    seg_len = math.hypot(x2 - x1, y2 - y1)
    mid_side = min(215, max(124, round(max(126.0, seg_len * 1.40))))
    patches = [
        extract_square_patch(frame, (x1 + x2) / 2, (y1 + y2) / 2, mid_side, out_size=out_size),
        extract_square_patch(frame, x1, y1, 126, out_size=out_size),
    ]
    if seg_len > 75:
        patches.append(extract_square_patch(frame, x2, y2, 126, out_size=out_size))
    return patches


def local_swipe_patches(frame, path, side):
    """Inspect both endpoints and evenly spaced positions along the held swipe."""
    (x1, y1), (x2, y2) = path
    steps = max(1, math.ceil(math.hypot(x2 - x1, y2 - y1) / (.60 * side)))
    return [extract_square_patch(frame, x1 + (x2 - x1) * i / steps, y1 + (y2 - y1) * i / steps, side)
            for i in range(steps + 1)]


class BombPatchVerifier:
    """Fast batched GPU/CPU inference wrapper for pre-swipe bomb verification."""

    def __init__(self, weights=DEFAULT_WEIGHTS, device=None, *, threshold=None, guard_threshold=None,
                 guard_profile=None):
        self.weights_path = Path(weights)
        if not self.weights_path.is_file():
            raise FileNotFoundError(f'Bomb patch verifier weights not found: {self.weights_path}')
        resolved_device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        if str(resolved_device).isdigit():
            resolved_device = f'cuda:{resolved_device}'
        self.device = torch.device(resolved_device)

        checkpoint = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        self.model = BombPatchNet().to(self.device)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()

        self.threshold = float(checkpoint.get('threshold', 0.48) if threshold is None else threshold)
        self.guard_threshold = float(
            checkpoint.get('guard_threshold', 0.45) if guard_threshold is None else guard_threshold
        )
        self.guard_profile = guard_profile
        # Warm up kernel once so real-time inference takes ~1-2 ms.
        self.predict_probs([np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)])

    def predict_probs(self, patches):
        if not patches:
            return []
        array = np.stack(patches, axis=0)  # (B, H, W, 3) uint8 BGR
        tensor = torch.from_numpy(array).to(self.device, non_blocking=True)
        tensor = tensor.permute(0, 3, 1, 2).contiguous().float().mul_(1.0 / 255.0)
        with torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.sigmoid(logits)
        return probs.detach().cpu().tolist()

    def fruit_bomb_prob(self, frame, rect, *, cleared_bombs=()):
        patch = fruit_neighborhood_patch(frame, rect, cleared_bombs=cleared_bombs)
        return self.predict_probs([patch])[0]

    def path_has_bomb(self, frame, path, *, threshold=None, cleared_bombs=()):
        limit = self.guard_threshold if threshold is None else threshold
        source = (
            _mask_cleared_bombs(frame, cleared_bombs, protected_path=path, roi_bounds=_path_patch_bounds(path))
            if cleared_bombs else frame
        )
        patches = swipe_corridor_patches(source, path)
        probs = self.predict_probs(patches)
        peak = max(probs) if probs else 0.0
        return peak >= limit, peak

    def paths_have_bombs(self, frame, candidates):
        """Score candidate swipes in one batch, retaining each path's own mask."""
        patches = []
        ends = [0]
        wood_bgr = None
        for path, cleared in candidates:
            if cleared:
                if wood_bgr is None:
                    wood_bgr = np.median(frame[::24, ::24].reshape(-1, 3), axis=0).astype(np.uint8)
                source = _mask_cleared_bombs(
                    frame, cleared, protected_path=path, roi_bounds=_path_patch_bounds(path), wood_bgr=wood_bgr
                )
            else:
                source = frame
            patches.extend(swipe_corridor_patches(source, path))
            ends.append(len(patches))
        probs = self.predict_probs(patches)
        return [max(probs[a:b]) >= self.guard_threshold for a, b in zip(ends, ends[1:])]

    # 【汇报 08】在刀路周围裁出局部图块，用卷积网络判断是否可能有炸弹。True 表示拦截。
    def guard_path_has_bomb(self, frame, path, *, cleared_bombs=()):
        profile = self.guard_profile
        if profile is None:
            return self.path_has_bomb(frame, path, cleared_bombs=cleared_bombs)[0]
        source = (
            _mask_cleared_bombs(
                frame, cleared_bombs, protected_path=path,
                roi_bounds=_path_patch_bounds(path, max(112, profile.side // 2 + 6)),
            )
            if cleared_bombs else frame
        )
        patches = swipe_corridor_patches(source, path)
        count = len(patches)
        scores = self.predict_probs(patches + local_swipe_patches(source, path, profile.side))
        return max(scores[:count]) >= self.guard_threshold or max(scores[count:]) >= profile.threshold
