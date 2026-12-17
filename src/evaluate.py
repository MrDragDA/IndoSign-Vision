"""Evaluation helpers: Ultralytics validation, per-class tables, speed benchmark."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RUNS


def get_device():
    import torch
    return 0 if torch.cuda.is_available() else "cpu"


def run_val(model, data_yaml, split="test", imgsz=640, batch=16, device=None, plots=False,
            name="val", workers=2):
    """Validate on `split` of data_yaml. Returns (summary_dict, per_class_DataFrame)."""
    device = get_device() if device is None else device
    r = model.val(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, device=device,
                  conf=0.001, iou=0.6, plots=plots, project=str(RUNS / "val"), name=name,
                  exist_ok=True, verbose=False, workers=workers)
    b = r.box
    f1 = np.asarray(b.f1)
    summary = {
        "map50": float(b.map50),
        "map50_95": float(b.map),
        "precision": float(b.mp),
        "recall": float(b.mr),
        "f1": float(f1.mean()) if f1.size else 0.0,
        "classes_evaluated": int(len(b.ap_class_index)),
    }
    per = pd.DataFrame({
        "class_id": [int(c) for c in b.ap_class_index],
        "class": [r.names[int(c)] for c in b.ap_class_index],
        "precision": np.asarray(b.p),
        "recall": np.asarray(b.r),
        "f1": f1,
        "ap50": np.asarray(b.ap50),
        "ap50_95": np.asarray(b.ap),
    })
    return summary, per


def benchmark_speed(model, image_paths, imgsz=640, device=None, half=False, warmup=20, n=200):
    """Per-image latency at batch size 1 on identical images for every model."""
    device = get_device() if device is None else device
    paths = [str(p) for p in list(image_paths)[:n]]
    for p in paths[:warmup]:
        model.predict(p, imgsz=imgsz, device=device, half=half, verbose=False)
    pre, inf, post = [], [], []
    for p in paths:
        sp = model.predict(p, imgsz=imgsz, device=device, half=half, verbose=False)[0].speed
        pre.append(sp["preprocess"]); inf.append(sp["inference"]); post.append(sp["postprocess"])
    total = float(np.mean(pre) + np.mean(inf) + np.mean(post))
    return {"preprocess_ms": float(np.mean(pre)), "inference_ms": float(np.mean(inf)),
            "postprocess_ms": float(np.mean(post)), "total_ms": total, "fps": 1000.0 / total}


def model_footprint(model, weights_path):
    params = sum(p.numel() for p in model.model.parameters()) / 1e6
    return {"params_M": round(params, 2), "size_MB": round(Path(weights_path).stat().st_size / 1e6, 1)}
