"""Condition-aware environmental augmentation for Indonesian road scenes.

Every transform has the signature  fn(img_bgr, boxes, severity, rng) -> (img, boxes)
  * img      : uint8 BGR image
  * boxes    : [(cls, cx, cy, w, h), ...] normalised YOLO boxes
  * severity : float in [0, 1]
  * rng      : numpy Generator

Design rules (so the label stays valid):
  * NO horizontal flips (left/right signs would change meaning).
  * Colour changes stay mild enough that red/blue/yellow sign classes stay distinguishable.
  * Occlusion never hides more than ~40 % of a sign.
  * Only `small_scale` moves boxes, and it updates them.
Implemented with OpenCV/NumPy only, so it does not depend on Albumentations' API version.
"""
from __future__ import annotations

import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .dataset_utils import (imread, imwrite, list_samples, parse_label_file,
                            write_data_yaml, write_label_file)


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ transforms
def low_light(img, boxes, s, rng):
    """Night / poorly lit road: gamma + gain + cool tint + sensor noise."""
    x = img.astype(np.float32) / 255.0
    x = np.power(x, 1.2 + 1.0 * s) * (0.75 - 0.60 * s)
    x *= np.array([1.10, 1.00, 0.88], dtype=np.float32)  # BGR: slightly blue
    x += rng.normal(0, 0.008 + 0.03 * s, x.shape).astype(np.float32)
    return _u8(x * 255), boxes


def rain(img, boxes, s, rng):
    """Tropical rain: slanted streaks + haze + loss of sharpness."""
    h, w = img.shape[:2]
    scale = max(h, w) / 640
    n = int((250 + 1500 * s) * (h * w) / (640 * 640))
    length = int(rng.integers(14, 28) * scale)
    slant = int(rng.integers(-10, 11) * scale)
    layer = np.zeros((h, w), np.uint8)
    for x, y in zip(rng.integers(0, w, n), rng.integers(0, h, n)):
        cv2.line(layer, (int(x), int(y)), (int(x + slant), int(y + length)), 255, 1)
    layer = cv2.GaussianBlur(layer, (3, 3), 0)
    haze = 0.10 + 0.30 * s
    out = img.astype(np.float32) * (1 - haze) + 175 * haze
    out = cv2.GaussianBlur(out, (0, 0), 0.4 + 1.0 * s)
    a = (layer.astype(np.float32) / 255.0)[..., None] * (0.35 + 0.40 * s)
    return _u8(out * (1 - a) + 235 * a), boxes


def motion_blur(img, boxes, s, rng):
    """Camera shake / vehicle vibration: directional line kernel."""
    scale = max(img.shape[:2]) / 640
    k = max(3, int((5 + 30 * s) * scale) | 1)
    angle = rng.uniform(-25, 25) if rng.random() < 0.7 else rng.uniform(0, 180)
    kern = np.zeros((k, k), np.float32)
    c = k // 2
    dx, dy = c * np.cos(np.deg2rad(angle)), c * np.sin(np.deg2rad(angle))
    cv2.line(kern, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    kern /= kern.sum()
    return cv2.filter2D(img, -1, kern), boxes


def faded(img, boxes, s, rng):
    """Sun-bleached / worn-out signs: desaturate + flatten contrast, applied to the sign regions."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 1 - 0.70 * s
    f = cv2.cvtColor(_u8(hsv), cv2.COLOR_HSV2BGR).astype(np.float32)
    f = (f - f.mean()) * (1 - 0.45 * s) + f.mean() + 30 * s
    f = f * (1 - 0.12 * s) + np.array([200, 215, 235], np.float32) * 0.12 * s
    f = cv2.GaussianBlur(f, (0, 0), 0.3 + 0.8 * s)
    if not boxes:
        return _u8(f), boxes
    mask = np.zeros((h, w), np.uint8)
    for _, cx, cy, bw, bh in boxes:
        x1, x2 = int((cx - bw / 2 * 1.15) * w), int((cx + bw / 2 * 1.15) * w)
        y1, y2 = int((cy - bh / 2 * 1.15) * h), int((cy + bh / 2 * 1.15) * h)
        mask[max(y1, 0):y2, max(x1, 0):x2] = 255
    m = (cv2.GaussianBlur(mask, (0, 0), 3).astype(np.float32) / 255.0)[..., None]
    return _u8(img.astype(np.float32) * (1 - m) + f * m), boxes


def fog(img, boxes, s, rng):
    """Haze / smoke / heavy cloud: veil + low contrast."""
    a = 0.20 + 0.50 * s
    out = img.astype(np.float32) * (1 - a) + 220 * a
    out = cv2.GaussianBlur(out, (0, 0), 0.3 + 0.7 * s)
    return _u8(out), boxes


def occlusion(img, boxes, s, rng):
    """Vegetation-like blobs covering up to ~40 % of one sign (label stays valid)."""
    if not boxes:
        return img, boxes
    h, w = img.shape[:2]
    _, cx, cy, bw, bh = boxes[int(rng.integers(len(boxes)))]
    x1, x2, y1, y2 = (cx - bw / 2) * w, (cx + bw / 2) * w, (cy - bh / 2) * h, (cy + bh / 2) * h
    bwp, bhp = x2 - x1, y2 - y1
    f = 0.12 + 0.28 * s
    rx1, ry1, rx2, ry2 = x1 - 0.1 * bwp, y1 - 0.1 * bhp, x2 + 0.1 * bwp, y2 + 0.1 * bhp
    mode = rng.choice(["left", "right", "top", "bottom", "corner"])
    if mode == "left":
        rx2 = x1 + f * bwp
    elif mode == "right":
        rx1 = x2 - f * bwp
    elif mode == "top":
        ry2 = y1 + f * bhp
    elif mode == "bottom":
        ry1 = y2 - f * bhp
    else:
        if rng.random() < 0.5:
            rx2 = x1 + 1.3 * f * bwp
        else:
            rx1 = x2 - 1.3 * f * bwp
        if rng.random() < 0.5:
            ry2 = y1 + 1.3 * f * bhp
        else:
            ry1 = y2 - 1.3 * f * bhp
    rw, rh = max(rx2 - rx1, 2), max(ry2 - ry1, 2)
    layer, mask = img.copy(), np.zeros((h, w), np.uint8)
    n = int(np.clip(rw * rh / (24 * 24), 6, 60))
    for _ in range(n):
        px, py = rng.uniform(rx1, rx2), rng.uniform(ry1, ry2)
        ax = max(2, int(rng.uniform(0.15, 0.40) * min(rw, rh)) + 2)
        ay = max(2, int(ax * rng.uniform(0.4, 1.0)))
        ang = float(rng.uniform(0, 180))
        if rng.random() < 0.85:   # leaves (BGR)
            col = (int(rng.integers(15, 70)), int(rng.integers(70, 150)), int(rng.integers(20, 90)))
        else:                     # branches / dirt
            col = (int(rng.integers(20, 50)), int(rng.integers(40, 70)), int(rng.integers(50, 90)))
        cv2.ellipse(layer, (int(px), int(py)), (ax, ay), ang, 0, 360, col, -1)
        cv2.ellipse(mask, (int(px), int(py)), (ax, ay), ang, 0, 360, 255, -1)
    m = (cv2.GaussianBlur(mask, (0, 0), 1.2).astype(np.float32) / 255.0)[..., None]
    return _u8(img.astype(np.float32) * (1 - m) + layer.astype(np.float32) * m), boxes


def small_scale(img, boxes, s, rng):
    """Distant sign: shrink the whole frame onto a blurred backdrop, boxes updated."""
    h, w = img.shape[:2]
    sc = float(np.clip(0.90 - 0.65 * s, 0.25, 0.95))
    nw, nh = max(int(w * sc), 8), max(int(h * sc), 8)
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    left = int(rng.integers(0, w - nw + 1))
    top = int(rng.integers(0, h - nh + 1))
    # out-of-focus backdrop (no duplicated signs, unlike reflect padding), small frame pasted on top
    out = cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), 25)
    out[top:top + nh, left:left + nw] = small
    new = [(c, (left + cx * nw) / w, (top + cy * nh) / h, bw * nw / w, bh * nh / h)
           for c, cx, cy, bw, bh in boxes]
    return out, new


CONDITIONS = {
    "low_light": low_light,
    "rain": rain,
    "motion_blur": motion_blur,
    "faded": faded,
    "fog": fog,
    "occlusion": occlusion,
    "small_scale": small_scale,
}
# geometry first, then scene changes, then optics/weather on top
ORDER = ["small_scale", "occlusion", "faded", "fog", "low_light", "motion_blur", "rain"]


def apply_conditions(img, boxes, names, severities, rng):
    for name in sorted(names, key=ORDER.index):
        img, boxes = CONDITIONS[name](img, boxes, severities[name], rng)
    return img, boxes


def apply_random_environment(img, boxes, rng, s_range=(0.2, 0.7), p_combine=0.25):
    names = list(CONDITIONS)
    chosen = [str(rng.choice(names))]
    if rng.random() < p_combine:
        chosen.append(str(rng.choice([n for n in names if n != chosen[0]])))
    sev = {n: float(rng.uniform(*s_range)) for n in chosen}
    img, boxes = apply_conditions(img, boxes, chosen, sev, rng)
    return img, boxes, sorted(chosen, key=ORDER.index), sev


# ------------------------------------------------------- dataset-level builders
def _make_variant(args):
    img_path, lbl_path, dst_img, dst_lbl, k, seed, s_range = args
    img = imread(img_path)
    if img is None:
        return None
    rng = np.random.default_rng(seed)
    boxes, _, _ = parse_label_file(lbl_path)
    out, nb, conds, _ = apply_random_environment(img, boxes, rng, s_range)
    stem = f"{Path(img_path).stem}__env{k}"
    imwrite(Path(dst_img) / f"{stem}.jpg", out)
    write_label_file(Path(dst_lbl) / f"{stem}.txt", nb)
    return "+".join(conds)


def build_env_train(src_root, dst_root, classes, ratio=1.0, seed=42, s_range=(0.2, 0.7),
                    workers=4, val_root=None):
    """Create dst_root/train = original train images + environmental variants.

    ratio=1.0 -> about one augmented copy per original (training set doubles).
    valid/test are NOT copied; data.yaml points to val_root (default: src_root).
    Returns (data_yaml_path, DataFrame with the condition of every variant).
    """
    src_root, dst_root = Path(src_root), Path(dst_root)
    val_root = Path(val_root or src_root)
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_img, dst_lbl = dst_root / "train" / "images", dst_root / "train" / "labels"
    dst_img.mkdir(parents=True)
    dst_lbl.mkdir(parents=True)

    rng = np.random.default_rng(seed)
    tasks = []
    for i, (ip, lp) in enumerate(list_samples(src_root, "train")):
        shutil.copy2(ip, dst_img / ip.name)
        if lp.exists():
            shutil.copy2(lp, dst_lbl / lp.name)
        n = int(ratio) + int(rng.random() < ratio - int(ratio))
        for k in range(n):
            tasks.append((ip, lp, dst_img, dst_lbl, k, seed * 100_003 + i * 17 + k, s_range))

    if workers and workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(tqdm(ex.map(_make_variant, tasks, chunksize=32), total=len(tasks), desc="env augment"))
    else:
        res = [_make_variant(t) for t in tqdm(tasks, desc="env augment")]

    yaml_path = write_data_yaml(dst_root, classes, train=dst_img,
                                val=val_root / "valid" / "images", test=val_root / "test" / "images")
    stats = pd.DataFrame({"condition": [r for r in res if r]})
    return yaml_path, stats


def build_robustness_benchmark(test_dir, out_root, classes, conditions=None, severity=0.85, seed=42):
    """Apply each condition (fixed, strong severity) to every test image.

    severity 0.85 is deliberately a bit harder than the training range (0.2-0.7), so the
    benchmark is a stress test rather than a re-run of the training distribution.
    Returns {condition: data_yaml_path}.
    """
    test_dir, out_root = Path(test_dir), Path(out_root)
    conds = conditions or list(CONDITIONS)
    samples = [(p, test_dir / "labels" / (p.stem + ".txt"))
               for p in sorted((test_dir / "images").iterdir())
               if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    yamls = {}
    for ci, cond in enumerate(conds):
        d = out_root / cond
        if d.exists():
            shutil.rmtree(d)
        (d / "images").mkdir(parents=True)
        (d / "labels").mkdir(parents=True)
        for i, (ip, lp) in enumerate(tqdm(samples, desc=f"benchmark: {cond}")):
            img = imread(ip)
            if img is None:
                continue
            rng = np.random.default_rng(seed + 1009 * ci + i)
            boxes, _, _ = parse_label_file(lp)
            out, nb = CONDITIONS[cond](img, boxes, severity, rng)
            imwrite(d / "images" / f"{ip.stem}.jpg", out)
            write_label_file(d / "labels" / f"{ip.stem}.txt", nb)
        yamls[cond] = write_data_yaml(d, classes, train=d / "images", val=d / "images", test=d / "images")
    return yamls
