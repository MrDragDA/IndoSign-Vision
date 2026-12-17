"""Training wrapper.  Notebook:  from src.train import train_one
CLI (more reliable than a notebook on Windows):  python -m src.train yolov8n_std yolov8s_std
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

from .config import MODELS, RESULTS, RUNS
from .experiments import EXPERIMENTS, HYP, data_yaml

LOG_DIR = RESULTS / "train_logs"


def train_one(name: str, force: bool = False, **overrides):
    import torch
    from ultralytics import YOLO

    exp = EXPERIMENTS[name]
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    marker = LOG_DIR / f"{name}.json"
    if marker.exists() and not force:
        print(f"[skip] {name} already trained ({marker.name}). Use force=True to retrain.")
        return MODELS / f"{name}.pt"

    dy = data_yaml(exp["data"])
    if not dy.exists():
        raise FileNotFoundError(f"{dy} not found - run notebooks 02 and 03 first.")

    run_dir = RUNS / name
    last = run_dir / "weights" / "last.pt"
    kwargs = dict(HYP, **overrides)
    device = 0 if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    if last.exists() and not force:
        print(f"[resume] continuing interrupted run {name}")
        YOLO(str(last)).train(resume=True)
    else:
        model = YOLO(exp["weights"])          # COCO-pretrained weights = transfer learning
        extra = {"freeze": exp["freeze"]} if exp.get("freeze") else {}
        model.train(data=str(dy), device=device, project=str(RUNS), name=name, exist_ok=True,
                    pretrained=exp["pretrained"], **extra, **kwargs)

    best = run_dir / "weights" / "best.pt"
    MODELS.mkdir(exist_ok=True)
    shutil.copy2(best, MODELS / f"{name}.pt")
    marker.write_text(json.dumps({"name": name, "minutes": round((time.time() - t0) / 60, 1),
                                  "data": exp["data"], "weights": exp["weights"],
                                  "hyp": kwargs}, indent=2), encoding="utf-8")
    print(f"[done] {name} -> saved_models/{name}.pt")
    return MODELS / f"{name}.pt"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=[n for n, e in EXPERIMENTS.items() if e["main"]])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for n in args.names:
        train_one(n, force=args.force)
