"""Helpers for reading, inspecting, cleaning and exporting YOLO-format datasets."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from tqdm.auto import tqdm

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": ["train"], "valid": ["valid", "val", "validation"], "test": ["test"]}
# Roboflow export names look like  <original>_jpg.rf.<32 hex chars>.jpg
RF_PATTERN = re.compile(r"^(?P<base>.+?)\.rf\.(?P<hash>[0-9a-f]{32})$")


# --------------------------------------------------------------------------- I/O
def imread(path):
    """cv2.imread that also works with non-ASCII Windows paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path, img, quality: int = 92) -> bool:
    ext = Path(path).suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if ok:
        buf.tofile(str(path))
    return ok


# ----------------------------------------------------------------- dataset layout
def find_split_dir(root, split: str):
    for alias in SPLIT_ALIASES[split]:
        d = Path(root) / alias
        if d.is_dir():
            return d
    return None


def read_data_yaml(root) -> dict:
    root = Path(root)
    for name in ("data.yaml", "data.yml"):
        if (root / name).exists():
            return yaml.safe_load((root / name).read_text(encoding="utf-8"))
    found = sorted(root.glob("*.y*ml"))
    if found:
        return yaml.safe_load(found[0].read_text(encoding="utf-8"))
    raise FileNotFoundError(f"No data.yaml found in {root}")


def class_names_from_yaml(cfg: dict) -> list[str]:
    names = cfg["names"]
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=int)]
    return [str(n) for n in names]


def list_samples(root, split: str):
    """[(image_path, label_path), ...] for root/<split>/images + labels."""
    d = find_split_dir(root, split)
    if d is None or not (d / "images").is_dir():
        return []
    return [
        (p, d / "labels" / (p.stem + ".txt"))
        for p in sorted((d / "images").iterdir())
        if p.suffix.lower() in IMG_EXT
    ]


def build_inventory(dataset_roots: dict) -> pd.DataFrame:
    rows = []
    for ds, root in dataset_roots.items():
        for split in ("train", "valid", "test"):
            for img, lbl in list_samples(root, split):
                rows.append({"dataset": ds, "split": split, "img": str(img), "lbl": str(lbl)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- labels
def parse_label_file(path):
    """Return (boxes, n_bad_lines, n_polygon_lines).

    boxes = [(cls, cx, cy, w, h), ...] normalised. Polygon (segmentation) lines are
    converted to their bounding box. Lines that cannot be parsed are counted as bad.
    """
    boxes, bad, poly = [], 0, 0
    path = Path(path)
    if not path.exists():
        return boxes, bad, poly
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            cls = int(float(parts[0]))
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            bad += 1
            continue
        if len(vals) == 4:
            boxes.append((cls, *vals))
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            xs, ys = vals[0::2], vals[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            boxes.append((cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
            poly += 1
        else:
            bad += 1
    return boxes, bad, poly


def write_label_file(path, boxes):
    lines = [f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes]
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def clip_box(cx, cy, w, h, min_size: float = 0.002):
    x1, x2 = max(cx - w / 2, 0.0), min(cx + w / 2, 1.0)
    y1, y2 = max(cy - h / 2, 0.0), min(cy + h / 2, 1.0)
    w2, h2 = x2 - x1, y2 - y1
    if w2 < min_size or h2 < min_size:
        return None
    return (x1 + x2) / 2, (y1 + y2) / 2, w2, h2


def roboflow_base(stem: str) -> str:
    m = RF_PATTERN.match(stem)
    return m.group("base") if m else stem


def normalize_name(s: str) -> str:
    s = str(s).strip().lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", s)


# ------------------------------------------------------------ duplicate detection
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_phashes(paths, hash_size: int = 8) -> np.ndarray:
    import imagehash

    out = []
    for p in tqdm(paths, desc="perceptual hashing"):
        try:
            with Image.open(p) as im:
                out.append(int(str(imagehash.phash(im.convert("RGB"), hash_size=hash_size)), 16))
        except Exception:  # unreadable image -> unique pseudo-hash so it never matches
            out.append(int(hashlib.md5(str(p).encode()).hexdigest()[:16], 16))
    return np.asarray(out, dtype=np.uint64)


def near_duplicate_pairs(hashes: np.ndarray, threshold: int = 4, block: int = 256):
    """All index pairs (a<b) whose 64-bit pHash Hamming distance is <= threshold."""
    h = np.asarray(hashes, dtype=np.uint64)
    n, pairs = len(h), []
    for s in range(0, n, block):
        e = min(s + block, n)
        x = np.ascontiguousarray(np.bitwise_xor(h[s:e, None], h[None, :]))
        d = _POP[x.view(np.uint8).reshape(e - s, n, 8)].sum(axis=2)
        ii, jj = np.nonzero(d <= threshold)
        pairs.extend((int(a + s), int(b)) for a, b in zip(ii, jj) if a + s < b)
    return pairs


def mark_duplicates(splits, hashes, threshold: int = 4):
    """Boolean 'drop' mask. Priority test > valid > train, so a train image that
    duplicates a valid/test image is the one removed (no leakage). Inside one
    split the first image is kept."""
    prio_map = {"test": 0, "valid": 1, "train": 2}
    prio = np.array([prio_map[s] for s in splits])
    pairs = near_duplicate_pairs(hashes, threshold)
    drop = np.zeros(len(prio), dtype=bool)
    for a, b in pairs:
        if prio[a] == prio[b]:
            loser = b
        else:
            loser = a if prio[a] > prio[b] else b
        drop[loser] = True
    return drop, pairs


# ----------------------------------------------------------------------- export
def remap_boxes(boxes, dataset, id_map):
    new, dropped = [], False
    for c, cx, cy, w, h in boxes:
        u = id_map.get((dataset, c))
        if u is None:
            dropped = True
            continue
        clipped = clip_box(cx, cy, w, h)
        if clipped is not None:
            new.append((u, *clipped))
    return new, dropped


def write_data_yaml(root, names, train=None, val=None, test=None, filename="data.yaml"):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "path": root.as_posix(),
        "train": Path(train or root / "train" / "images").as_posix(),
        "val": Path(val or root / "valid" / "images").as_posix(),
        "test": Path(test or root / "test" / "images").as_posix(),
        "nc": len(names),
        "names": {i: n for i, n in enumerate(names)},
    }
    out = root / filename
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def _place(src, dst, hardlink):
    if hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:      # different drive / filesystem without hardlinks
            pass
    shutil.copy2(src, dst)


def export_records(df, id_map, out_root, classes, drop_images_with_dropped_classes=True, hardlink=False):
    """Copy (or hard-link, to save disk) kept images to out_root/<split>/images and write remapped labels."""
    out_root = Path(out_root)
    if out_root.exists():
        shutil.rmtree(out_root)
    skipped = 0
    for r in tqdm(list(df.itertuples()), desc=f"export {out_root.name}"):
        boxes, _, _ = parse_label_file(r.lbl)
        new, dropped = remap_boxes(boxes, r.dataset, id_map)
        if dropped and drop_images_with_dropped_classes:
            skipped += 1
            continue
        sd = out_root / r.split
        (sd / "images").mkdir(parents=True, exist_ok=True)
        (sd / "labels").mkdir(parents=True, exist_ok=True)
        ip = Path(r.img)
        stem = f"{r.dataset}__{ip.stem}"
        _place(ip, sd / "images" / (stem + ip.suffix.lower()), hardlink)
        write_label_file(sd / "labels" / (stem + ".txt"), new)
    write_data_yaml(out_root, classes)
    return skipped


def make_subset(src_dir, dst_dir, fn):
    """Copy images from src_dir/images to dst_dir. fn(boxes) -> new boxes, or None to skip."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    (dst_dir / "images").mkdir(parents=True)
    (dst_dir / "labels").mkdir(parents=True)
    n = 0
    for img in sorted((src_dir / "images").iterdir()):
        if img.suffix.lower() not in IMG_EXT:
            continue
        boxes, _, _ = parse_label_file(src_dir / "labels" / (img.stem + ".txt"))
        new = fn(boxes)
        if new is None:
            continue
        shutil.copy2(img, dst_dir / "images" / img.name)
        write_label_file(dst_dir / "labels" / (img.stem + ".txt"), new)
        n += 1
    return n


def count_instances(root, split: str, nc: int) -> np.ndarray:
    counts = np.zeros(nc, dtype=int)
    for _, lbl in list_samples(root, split):
        for c, *_ in parse_label_file(lbl)[0]:
            if 0 <= c < nc:
                counts[c] += 1
    return counts
