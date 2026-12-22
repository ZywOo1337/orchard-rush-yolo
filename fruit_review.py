"""Plix 的局部复核。只判断已经找到的水果，不负责搜寻目标或判断炸弹。"""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


WEIGHTS = Path(__file__).resolve().parent / 'weights' / 'fruit_check.onnx'
# 与训练文件的输出顺序一致。other 表示其他整果，不能拿它替换 YOLO 的具体标签。
CLASSES = ('other', 'peach', 'mango', 'orange', 'fragment')
SIMILAR = frozenset(CLASSES[1:4])


@lru_cache(maxsize=1)
def load_reviewer():
    """只在启动时加载一次，兼容中文路径。缺少附加权重时仍可运行原检测流程。"""
    if not WEIGHTS.is_file():
        return None
    return cv2.dnn.readNetFromONNX(np.fromfile(WEIGHTS, dtype=np.uint8))


# 【汇报 04】按候选框截出带少量周边的图块，统一尺寸后批量复核。返回每个图块的类别概率和裁图。
def _classify(frame, rects):
    """按训练时的比例留出一圈背景，让模型看清果皮轮廓和切面。整批只推理一次。"""
    net = load_reviewer()
    if net is None or not rects:
        return None
    crops = []
    for x, y, a, b in rects:
        side = max(42, round(max(a - x, b - y) * 1.22))
        patch = cv2.getRectSubPix(frame, (side, side), ((x + a) / 2, (y + b) / 2))
        crops.append(cv2.resize(patch, (68, 68)))
    net.setInput(cv2.dnn.blobFromImages(crops, 1 / 255., (32, 32)))
    logits = net.forward()
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True), crops


# 【汇报 04】score 是局部模型给出的碎片概率，与 YOLO 的水果置信度含义不同。
# 返回 True 只表示这一次候选应被排除。旋转、遮挡仍可能引起误判。
def _is_fragment(label, score, crop, rect=None):
    """黄色切面和完整柠檬很容易混淆，结合局部模型、果核和切面判断。"""
    if label != 'lemon':
        return score >= .82
    if score < .60:
        return False
    # 只看 68×68 小图中间的 20×20，避开果皮外溅出的汁液。
    # 露出的长条果核有浅色核仁和较深的外圈，整颗柠檬通常是均匀的黄色。
    core = crop[24:44, 24:44]
    seed = cv2.countNonZero(cv2.inRange(core, (103, 160, 180), (170, 222, 236)))
    rim = cv2.countNonZero(cv2.inRange(core, (29, 110, 140), (103, 188, 222)))
    if (seed >= 20 and rim >= 32) or (score >= .97 and seed + rim >= 6):
        return True

    # 刚分开的半颗柠檬可能只露出果皮。只有模型也怀疑是碎片、形状变扁、
    # 黄色果皮不再填满主体且附近有亮色划痕时才排除。单独出现光标或果汁不算。
    if rect is None or score < .75:
        return False
    x, y, a, b = rect
    w, h = a - x, b - y
    if min(w, h) <= 0 or max(w, h) < 1.25 * min(w, h):
        return False
    body = crop[12:56, 12:56]
    area = body.shape[0] * body.shape[1]
    yellow = cv2.countNonZero(cv2.inRange(body, (21, 177, 180), (128, 255, 255)))
    bright = cv2.countNonZero(cv2.inRange(body, (183, 185, 185), (255, 255, 255)))
    return .15 * area <= yellow < .70 * area and bright >= .04 * area


def recovered_fragment(frame, track, center):
    """漏检后靠纹理找回的目标没有新检测框。检查当前位置，防止重新追上刚过滤的碎片。"""
    x, y = center
    w, h = track.size
    rect = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    result = _classify(frame, [rect])
    if result is None:
        return False
    scores, crops = result
    return _is_fragment(track.label, scores[0, 4], crops[0], rect)


# 输入是同一帧的全部候选。先分离炸弹和石榴，再检查普通水果的切面和易混类别。
def review_fruits(boxes, frame, allowed):
    """复核普通水果。炸弹不参与分类，石榴由独立的连切规则处理。"""
    candidates = [b for b in boxes if b.label not in ('bomb', 'pomegranate')]
    result = _classify(frame, [b.rect for b in candidates])
    if result is None:
        return boxes
    scores, crops = result
    kept = [b for b in boxes if b.label in ('bomb', 'pomegranate')]
    for box, probs, crop in zip(candidates, scores, crops):
        if _is_fragment(box.label, probs[4], crop, box.rect):
            continue
        best = int(probs.argmax())
        label = CLASSES[best]
        # 只有易混淆的三类能相互纠正。纹理和颜色证据不足就信任原标签。
        if box.label in SIMILAR and label in SIMILAR and label in allowed and probs[best] >= .85:
            # 高分复核只能让弱桃子进入观察队列。不能越过 0.35 的快速出刀门槛。
            score = max(box.confidence, .22) if label == 'peach' and probs[best] >= .95 else box.confidence
            box = replace(box, label=label, confidence=score)
        kept.append(box)
    return kept
