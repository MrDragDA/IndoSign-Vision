"""Central paths and constants for the IndoSign project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASETS = ROOT / "datasets"
RAW = DATASETS / "raw"                  # untouched downloads (dataset_a, dataset_b)
PROCESSED = DATASETS / "processed"      # cleaned / unified datasets
BENCH = DATASETS / "benchmark"          # robustness benchmark (simulated conditions)
REAL_ADVERSE = DATASETS / "real_adverse"  # optional: your own real rain/night/etc. photos
RESULTS = ROOT / "results"
MODELS = ROOT / "saved_models"
RUNS = ROOT / "runs"
APP_DIR = ROOT / "app"

RAW_DATASETS = {"dataset_a": RAW / "dataset_a", "dataset_b": RAW / "dataset_b"}

SEED = 42
IMGSZ = 640
SPLITS = ("train", "valid", "test")

for _p in (PROCESSED, BENCH, REAL_ADVERSE, RESULTS, MODELS, RUNS):
    _p.mkdir(parents=True, exist_ok=True)
