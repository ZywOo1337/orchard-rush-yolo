"""Train and evaluate the lightweight Patch Bomb Verifier CNN with fruit-over-bomb occlusion synthesis."""

import argparse
import json
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from bomb_verifier import BombPatchNet, DEFAULT_WEIGHTS, PATCH_SIZE, extract_square_patch


ROOT = Path(__file__).resolve().parent


def _load_split_records(dataset_dir: Path, split: str, names: list[str]):
    records = []
    img_dir = dataset_dir / 'images' / split
    lbl_dir = dataset_dir / 'labels' / split
    for img_path in sorted(img_dir.glob('*.jpg')):
        frame = cv2.imdecode(np.frombuffer(img_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        h, w = frame.shape[:2]
        lbl_path = lbl_dir / f'{img_path.stem}.txt'
        fruits, bombs = [], []
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip():
                    continue
                k, cx, cy, bw, bh = line.split()
                cls_name = names[int(k)]
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                rect = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
                if cls_name == 'bomb':
                    bombs.append(rect)
                else:
                    fruits.append((cls_name, rect))
        records.append((img_path.stem, frame, fruits, bombs))
    return records


def _extract_cutout(frame, rect):
    """Extract an object sprite cutout with a smooth foreground alpha mask (removing wood corners)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (round(v) for v in rect)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 28 or bh < 28:
        return None
    sprite = frame[y1:y2, x1:x2].copy()

    # Estimate local wood background from outer border corners of the bounding box
    c = max(3, min(bw, bh) // 7)
    corners = np.concatenate([
        sprite[:c, :c].reshape(-1, 3),
        sprite[:c, -c:].reshape(-1, 3),
        sprite[-c:, :c].reshape(-1, 3),
        sprite[-c:, -c:].reshape(-1, 3),
    ], axis=0)
    bg_bgr = np.median(corners, axis=0)
    diff = np.linalg.norm(sprite.astype(np.float32) - bg_bgr.astype(np.float32), axis=2)

    yy, xx = np.mgrid[0:bh, 0:bw]
    nx = (xx - (bw - 1) / 2) / max(1.0, bw * 0.50)
    ny = (yy - (bh - 1) / 2) / max(1.0, bh * 0.50)
    r = np.hypot(nx, ny)

    # Core interior stays solid; outer rim blends by color difference from wood background + soft ellipse
    ellipse = np.clip((1.06 - r) / 0.24, 0.0, 1.0)
    fg_color = np.clip((diff - 14.0) / 26.0, 0.0, 1.0)
    core = np.clip((0.72 - r) / 0.18, 0.0, 1.0)
    alpha = ellipse * np.maximum(core, fg_color)
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (5, 5), 1.1)
    return sprite, np.clip(alpha, 0.0, 1.0)


def _alpha_paste(canvas, sprite, alpha, cx, cy, scale=1.0, angle=0.0):
    sh, sw = sprite.shape[:2]
    if abs(scale - 1.0) > 0.03 or abs(angle) > 1.0:
        mat = cv2.getRotationMatrix2D((sw / 2, sh / 2), angle, scale)
        nw = max(16, round(sw * scale))
        nh = max(16, round(sh * scale))
        mat[0, 2] += (nw - sw) / 2
        mat[1, 2] += (nh - sh) / 2
        sprite = cv2.warpAffine(sprite, mat, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        alpha = cv2.warpAffine(alpha, mat, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        sh, sw = nh, nw

    ch, cw = canvas.shape[:2]
    x1 = round(cx - sw / 2)
    y1 = round(cy - sh / 2)
    x2, y2 = x1 + sw, y1 + sh

    sx1, sy1 = max(0, -x1), max(0, -y1)
    dx1, dy1 = max(0, x1), max(0, y1)
    dx2, dy2 = min(cw, x2), min(ch, y2)
    if dx2 <= dx1 or dy2 <= dy1:
        return
    sx2 = sx1 + (dx2 - dx1)
    sy2 = sy1 + (dy2 - dy1)

    roi = canvas[dy1:dy2, dx1:dx2].astype(np.float32)
    sp = sprite[sy1:sy2, sx1:sx2].astype(np.float32)
    al = alpha[sy1:sy2, sx1:sx2, None]
    canvas[dy1:dy2, dx1:dx2] = np.clip(roi * (1.0 - al) + sp * al, 0, 255).astype(np.uint8)


def _box_overlap_fraction(patch_box, target_rect):
    px1, py1, px2, py2 = patch_box
    tx1, ty1, tx2, ty2 = target_rect
    ix = max(0.0, min(px2, tx2) - max(px1, tx1))
    iy = max(0.0, min(py2, ty2) - max(py1, ty1))
    area = max(1.0, (tx2 - tx1) * (ty2 - ty1))
    return (ix * iy) / area


def build_patch_split(records, seed, *, pos_per_bomb=6, occ_count=550, fruit_cluster_neg=320, bg_neg_per_img=2):
    rng = random.Random(seed)
    real_pos, occ_pos, real_neg, synth_neg = [], [], [], []
    fruit_cutouts, bomb_cutouts, clean_bgs = [], [], []

    for _, frame, fruits, bombs in records:
        h, w = frame.shape[:2]
        # Collect cutouts strictly within this split (zero train/val/test leakage)
        for _, frect in fruits:
            if all(math.hypot((frect[0]+frect[2])/2 - (b[0]+b[2])/2,
                              (frect[1]+frect[3])/2 - (b[1]+b[3])/2) > 95 for b in bombs):
                cut = _extract_cutout(frame, frect)
                if cut is not None:
                    fruit_cutouts.append(cut)
        for brect in bombs:
            if all(math.hypot((brect[0]+brect[2])/2 - (f[1][0]+f[1][2])/2,
                              (brect[1]+brect[3])/2 - (f[1][1]+f[1][3])/2) > 75 for f in fruits):
                cut = _extract_cutout(frame, brect)
                if cut is not None:
                    bomb_cutouts.append(cut)

        # 1. Real safe fruit patches (Negative) & naturally close fruit-bomb patches (Positive)
        for fname, frect in fruits:
            fx, fy = (frect[0] + frect[2]) / 2, (frect[1] + frect[3]) / 2
            fsize = max(frect[2] - frect[0], frect[3] - frect[1])
            for scale in (2.0, 2.35):
                side = min(230, max(112, round(scale * fsize)))
                jx = fx + rng.uniform(-0.16, 0.16) * side
                jy = fy + rng.uniform(-0.16, 0.16) * side
                pbox = (jx - side / 2, jy - side / 2, jx + side / 2, jy + side / 2)
                max_b_ov = max((_box_overlap_fraction(pbox, b) for b in bombs), default=0.0)
                any_b_touch = any(_box_overlap_fraction(
                    (jx - side * 0.62, jy - side * 0.62, jx + side * 0.62, jy + side * 0.62), b
                ) > 0.0 for b in bombs)
                if max_b_ov >= 0.42:
                    real_pos.append(extract_square_patch(frame, jx, jy, side))
                elif not any_b_touch:
                    real_neg.append(extract_square_patch(frame, jx, jy, side))

        # 2. Real bomb patches (centered and off-center along simulated swipe corridors)
        for brect in bombs:
            bx, by = (brect[0] + brect[2]) / 2, (brect[1] + brect[3]) / 2
            bsize = max(brect[2] - brect[0], brect[3] - brect[1])
            for k in range(pos_per_bomb):
                low = min(215, max(116, round(bsize * 1.65)))
                high = max(low + 8, min(265, max(145, round(bsize * 2.75))))
                side = rng.randint(low, high)
                max_shift = 0.08 * side if k == 0 else 0.34 * side
                cx = bx + rng.uniform(-max_shift, max_shift)
                cy = by + rng.uniform(-max_shift, max_shift)
                pbox = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
                if _box_overlap_fraction(pbox, brect) >= 0.45:
                    real_pos.append(extract_square_patch(frame, cx, cy, side))

        # 3. Clean background / juice / HUD negative patches
        for _ in range(bg_neg_per_img):
            side = rng.randint(124, 220)
            cx = rng.uniform(side * 0.35, w - side * 0.35)
            cy = rng.uniform(side * 0.35, h - side * 0.35)
            guard_box = (cx - side * 0.65, cy - side * 0.65, cx + side * 0.65, cy + side * 0.65)
            if not any(_box_overlap_fraction(guard_box, b) > 0.0 for b in bombs):
                real_neg.append(extract_square_patch(frame, cx, cy, side))
                if not any(_box_overlap_fraction(guard_box, f[1]) > 0.05 for f in fruits) and len(clean_bgs) < 400:
                    raw_crop = extract_square_patch(frame, cx, cy, 180, out_size=180)
                    clean_bgs.append(raw_crop)

    # 4. Synthesize Fruit-Over-Bomb (30%~70% occluded bombs!) & Bomb-Over-Fruit positive patches
    if bomb_cutouts and fruit_cutouts and clean_bgs:
        for idx in range(occ_count):
            canvas = clean_bgs[rng.randrange(len(clean_bgs))].copy()
            b_sp, b_al = bomb_cutouts[rng.randrange(len(bomb_cutouts))]
            f_sp, f_al = fruit_cutouts[rng.randrange(len(fruit_cutouts))]
            b_scale = rng.uniform(0.84, 1.16)
            f_scale = rng.uniform(0.88, 1.22)
            b_ang = rng.uniform(-28, 28)
            f_ang = rng.uniform(-45, 45)

            # Place fruit near patch center (as if planner is evaluating this fruit!)
            fcx = 90 + rng.uniform(-16, 16)
            fcy = 90 + rng.uniform(-16, 16)
            radius = 0.5 * (max(b_sp.shape[:2]) * b_scale + max(f_sp.shape[:2]) * f_scale)
            # Offset 0.24..0.72 of combined radius => heavy partial overlap (30%~70% occlusion!)
            theta = rng.uniform(0, math.tau)
            dist = rng.uniform(0.24, 0.74) * radius
            bcx = fcx + math.cos(theta) * dist
            bcy = fcy + math.sin(theta) * dist
            bcx = min(152, max(28, bcx))
            bcy = min(152, max(28, bcy))

            if idx % 5 == 0:
                # Bomb in front of fruit
                _alpha_paste(canvas, f_sp, f_al, fcx, fcy, scale=f_scale, angle=f_ang)
                _alpha_paste(canvas, b_sp, b_al, bcx, bcy, scale=b_scale, angle=b_ang)
            else:
                # Hardest & most common dangerous case: Fruit occluding Bomb in front!
                _alpha_paste(canvas, b_sp, b_al, bcx, bcy, scale=b_scale, angle=b_ang)
                _alpha_paste(canvas, f_sp, f_al, fcx, fcy, scale=f_scale, angle=f_ang)
            occ_pos.append(cv2.resize(canvas, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA))

        # 5. Synthesize Fruit-Over-Fruit overlapping negative patches (prevents alpha-paste shortcut learning!)
        for _ in range(fruit_cluster_neg):
            canvas = clean_bgs[rng.randrange(len(clean_bgs))].copy()
            f1_sp, f1_al = fruit_cutouts[rng.randrange(len(fruit_cutouts))]
            f2_sp, f2_al = fruit_cutouts[rng.randrange(len(fruit_cutouts))]
            cx1, cy1 = 90 + rng.uniform(-18, 18), 90 + rng.uniform(-18, 18)
            theta = rng.uniform(0, math.tau)
            dist = rng.uniform(14, 52)
            _alpha_paste(canvas, f1_sp, f1_al, cx1, cy1, scale=rng.uniform(0.85, 1.18), angle=rng.uniform(-45, 45))
            _alpha_paste(canvas, f2_sp, f2_al, cx1 + math.cos(theta) * dist, cy1 + math.sin(theta) * dist,
                         scale=rng.uniform(0.85, 1.18), angle=rng.uniform(-45, 45))
            synth_neg.append(cv2.resize(canvas, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA))

    return {
        'real_pos': real_pos,
        'occ_pos': occ_pos,
        'real_neg': real_neg,
        'synth_neg': synth_neg,
    }


def _to_tensors(pos_list, neg_list):
    images = np.stack(pos_list + neg_list, axis=0)
    labels = np.array([1.0] * len(pos_list) + [0.0] * len(neg_list), dtype=np.float32)
    x = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float().mul_(1.0 / 255.0)
    y = torch.from_numpy(labels)
    return x, y


def _augment_batch(x):
    # Fast GPU batch augmentation: horizontal flip, vertical flip (20%), brightness & contrast jitter
    if torch.rand(1).item() < 0.5:
        x = torch.flip(x, dims=[3])
    if torch.rand(1).item() < 0.2:
        x = torch.flip(x, dims=[2])
    scale = torch.empty((x.size(0), 1, 1, 1), device=x.device).uniform_(0.86, 1.14)
    shift = torch.empty((x.size(0), 1, 1, 1), device=x.device).uniform_(-0.06, 0.06)
    return torch.clamp(x * scale + shift, 0.0, 1.0)


@torch.inference_mode()
def evaluate_probs(model, x, device):
    model.eval()
    probs = []
    for start in range(0, len(x), 256):
        batch = x[start:start + 256].to(device)
        probs.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(probs, axis=0) if probs else np.empty((0,), dtype=np.float32)


def compute_metrics(pos_real_p, pos_occ_p, neg_real_p, neg_synth_p, threshold):
    pos_all = np.concatenate([pos_real_p, pos_occ_p])
    neg_all = np.concatenate([neg_real_p, neg_synth_p])
    tp = int((pos_all >= threshold).sum())
    fn = int((pos_all < threshold).sum())
    fp = int((neg_all >= threshold).sum())
    tn = int((neg_all < threshold).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        'threshold': round(float(threshold), 3),
        'precision': round(float(precision), 4),
        'recall_all_bombs': round(float(recall), 4),
        'recall_real_bombs': round(float((pos_real_p >= threshold).mean()), 4),
        'recall_occluded_bombs': round(float((pos_occ_p >= threshold).mean()), 4),
        'safe_fruit_specificity': round(float((neg_real_p < threshold).mean()), 4),
        'safe_fruit_fpr': round(float((neg_real_p >= threshold).mean()), 4),
        'fruit_overlap_specificity': round(float((neg_synth_p < threshold).mean()), 4),
        'f1': round(float(f1), 4),
        'counts': {
            'real_pos': int(len(pos_real_p)),
            'occluded_pos': int(len(pos_occ_p)),
            'real_neg': int(len(neg_real_p)),
            'fruit_overlap_neg': int(len(neg_synth_p)),
        },
    }


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    names = (args.dataset / 'classes.txt').read_text(encoding='utf-8-sig').splitlines()

    print(f'Loading dataset splits from {args.dataset}...', flush=True)
    train_rec = _load_split_records(args.dataset, 'train', names)
    val_rec = _load_split_records(args.dataset, 'val', names)
    test_rec = _load_split_records(args.dataset, 'test', names)

    train_data = build_patch_split(train_rec, args.seed + 1, pos_per_bomb=6, occ_count=750, fruit_cluster_neg=420, bg_neg_per_img=2)
    val_data = build_patch_split(val_rec, args.seed + 2, pos_per_bomb=4, occ_count=180, fruit_cluster_neg=110, bg_neg_per_img=2)
    test_data = build_patch_split(test_rec, args.seed + 3, pos_per_bomb=4, occ_count=180, fruit_cluster_neg=110, bg_neg_per_img=2)

    x_train, y_train = _to_tensors(
        train_data['real_pos'] + train_data['occ_pos'],
        train_data['real_neg'] + train_data['synth_neg'],
    )
    print(f'Train patches: {len(x_train)} '
          f'(real_pos={len(train_data["real_pos"])}, occ_pos={len(train_data["occ_pos"])}, '
          f'real_neg={len(train_data["real_neg"])}, overlap_neg={len(train_data["synth_neg"])})', flush=True)

    val_tensors = {k: torch.from_numpy(np.stack(v, axis=0)).permute(0, 3, 1, 2).contiguous().float().mul_(1.0 / 255.0)
                   for k, v in val_data.items()}
    test_tensors = {k: torch.from_numpy(np.stack(v, axis=0)).permute(0, 3, 1, 2).contiguous().float().mul_(1.0 / 255.0)
                    for k, v in test_data.items()}

    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch, shuffle=True, drop_last=False)
    model = BombPatchNet().to(device)
    # Cost-sensitive weighting: missing a bomb is penalized higher than deferring a fruit for 1 frame
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.85], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-4)

    best_score = -1.0
    best_state = None
    best_threshold = 0.50

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            bx = _augment_batch(bx.to(device, non_blocking=True))
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
        scheduler.step()

        vp_real = evaluate_probs(model, val_tensors['real_pos'], device)
        vp_occ = evaluate_probs(model, val_tensors['occ_pos'], device)
        vn_real = evaluate_probs(model, val_tensors['real_neg'], device)
        vn_syn = evaluate_probs(model, val_tensors['synth_neg'], device)

        # Calibrate decision threshold on validation split: prioritize low false-positive rate on safe fruits
        # (>= 95.5% specificity) while maximizing real + occluded bomb recall.
        epoch_best_s = -1.0
        epoch_best_th = 0.50
        for th in np.linspace(0.40, 0.72, 33):
            spec_real = float((vn_real < th).mean())
            spec_syn = float((vn_syn < th).mean())
            rec_real = float((vp_real >= th).mean())
            rec_occ = float((vp_occ >= th).mean())
            penalty = max(0.0, 0.990 - spec_real) * 5.0 + max(0.0, 0.975 - spec_syn) * 2.5
            score = 0.40 * rec_real + 0.32 * rec_occ + 0.20 * spec_real + 0.08 * spec_syn - penalty
            if score > epoch_best_s:
                epoch_best_s = score
                epoch_best_th = float(th)

        if epoch_best_s > best_score:
            best_score = epoch_best_s
            best_threshold = epoch_best_th
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch in (1, 10, 20, 30, args.epochs):
            m = compute_metrics(vp_real, vp_occ, vn_real, vn_syn, epoch_best_th)
            print(f'Epoch {epoch:02d}/{args.epochs} | loss {total_loss/len(x_train):.4f} | '
                  f'th={m["threshold"]:.2f} real_bomb_rec={m["recall_real_bombs"]:.3f} '
                  f'occ_bomb_rec={m["recall_occluded_bombs"]:.3f} safe_spec={m["safe_fruit_specificity"]:.3f}',
                  flush=True)

    train_seconds = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()

    val_metrics = compute_metrics(
        evaluate_probs(model, val_tensors['real_pos'], device),
        evaluate_probs(model, val_tensors['occ_pos'], device),
        evaluate_probs(model, val_tensors['real_neg'], device),
        evaluate_probs(model, val_tensors['synth_neg'], device),
        best_threshold,
    )
    test_metrics = compute_metrics(
        evaluate_probs(model, test_tensors['real_pos'], device),
        evaluate_probs(model, test_tensors['occ_pos'], device),
        evaluate_probs(model, test_tensors['real_neg'], device),
        evaluate_probs(model, test_tensors['synth_neg'], device),
        best_threshold,
    )

    # Measure real-time 2-patch batched inference latency
    dummy = torch.zeros((2, 3, PATCH_SIZE, PATCH_SIZE), device=device)
    with torch.inference_mode():
        for _ in range(15):
            _ = model(dummy)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t_lat = time.perf_counter()
        for _ in range(100):
            _ = model(dummy)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t_lat) * 1000 / 100

    guard_threshold = round(max(0.36, best_threshold - 0.04), 3)
    args.weights_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'state_dict': best_state,
        'patch_size': PATCH_SIZE,
        'threshold': round(best_threshold, 3),
        'guard_threshold': guard_threshold,
        'val': val_metrics,
        'test': test_metrics,
    }, args.weights_out)

    summary = {
        'model': 'BombPatchNet (4-stage Conv-BN-SiLU + Dual Avg/Max Pool)',
        'parameters': sum(p.numel() for p in model.parameters()),
        'patch_size': PATCH_SIZE,
        'device': str(device),
        'epochs': args.epochs,
        'train_seconds': round(train_seconds, 2),
        'inference_2patch_batch_ms': round(latency_ms, 3),
        'threshold': round(best_threshold, 3),
        'guard_threshold': guard_threshold,
        'val': val_metrics,
        'test': test_metrics,
    }
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('\n=== BombPatchNet Final Summary ===', flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'plix_dataset_v2')
    parser.add_argument('--epochs', type=int, default=36)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--lr', type=float, default=2.2e-3)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', help='cuda:0 or cpu')
    parser.add_argument('--weights-out', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--report-out', type=Path, default=ROOT / 'runs' / 'bomb_verifier' / 'metrics.json')
    train(parser.parse_args())


if __name__ == '__main__':
    main()
