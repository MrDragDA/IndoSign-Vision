"""Experiment registry + shared training hyper-parameters.

Environment variables (handy for quick smoke tests):
  INDOSIGN_EPOCHS, INDOSIGN_WORKERS, INDOSIGN_BATCH, INDOSIGN_IMGSZ
"""
import os

from .config import PROCESSED

HYP = dict(
    epochs=int(os.environ.get("INDOSIGN_EPOCHS", 60)),
    imgsz=int(os.environ.get("INDOSIGN_IMGSZ", 640)),
    batch=int(os.environ.get("INDOSIGN_BATCH", 16)),
    patience=15,
    workers=int(os.environ.get("INDOSIGN_WORKERS", 4)),   # set 0 if training freezes on Windows
    seed=42,
    fliplr=0.0,      # NEVER flip traffic signs horizontally (left/right turn would swap meaning)
    flipud=0.0,
    degrees=0.0,
    plots=True,
)

# name -> setup. `data` is a folder inside datasets/processed/
EXPERIMENTS = {
    # --- the four main configurations -------------------------------------------------
    "yolov8n_std": dict(weights="yolov8n.pt", data="combined",     pretrained=True, main=True),
    "yolov8s_std": dict(weights="yolov8s.pt", data="combined",     pretrained=True, main=True),
    "yolov8n_env": dict(weights="yolov8n.pt", data="combined_env", pretrained=True, main=True),
    "yolov8s_env": dict(weights="yolov8s.pt", data="combined_env", pretrained=True, main=True),
    # --- optional transfer-learning ablations (set RUN_ABLATIONS = True in notebook 04) ----
    "yolov8n_scratch":  dict(weights="yolov8n.yaml", data="combined", pretrained=False, main=False),
    "yolov8n_freeze10": dict(weights="yolov8n.pt",   data="combined", pretrained=True, freeze=10, main=False),
}


def data_yaml(name: str):
    return PROCESSED / name / "data.yaml"
