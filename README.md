# IndoSign — Robust Detection and Classification of Indonesian Traffic Signs
**Transfer learning (COCO-pretrained YOLOv8) + condition-aware environmental augmentation + human-in-the-loop dataset expansion.**

## Layout
```
IndoSign/
├── datasets/raw/dataset_a|dataset_b     <- put your two downloads here (data.yaml + train/valid/test)
├── src/                                 <- shared code used by notebooks and the app
│   ├── dataset_utils.py                 parsing, pHash de-dup, leakage removal, export, subsets
│   ├── augment.py                       7 environmental conditions + dataset builders
│   ├── experiments.py / train.py        experiment registry, training wrapper (also a CLI)
│   └── evaluate.py                      validation, per-class table, speed benchmark
├── notebooks/  01 … 06                  run in order
├── app/        app.py db.py sign_info.py  Streamlit app (SQLite storage)
├── saved_models/ results/ runs/         produced by the notebooks
```

## Run order
| step | what it does | output |
|---|---|---|
| `01_dataset_inspection` | class names, split sizes, label health, box sizes, Roboflow copies | `results/01_*.csv` |
| `02_dataset_standardization` | **edit `results/class_mapping.csv`**, drop Roboflow copies, pHash near-duplicate + leakage removal, export `dataset_a`, `dataset_b`, `combined` | `datasets/processed/*`, `app/sign_info.json` |
| `03_environmental_augmentation` | preview conditions, build `combined_env`, build robustness benchmark | `datasets/processed/combined_env`, `datasets/benchmark/*` |
| `04_model_training` | trains 4 models (n/s × std/env); optional scratch/freeze ablations | `saved_models/*.pt` |
| `05_evaluation` | clean test, robustness, real photos, small objects, speed, per-class, confusion matrix, model selection | `results/model_comparison.csv`, `saved_models/indosign_best.pt` |
| `06_cross_dataset_generalization` | train A-only / B-only, 2×2 transfer matrix on shared classes | `results/06_cross_dataset.csv` |

Training from a terminal (more reliable than Jupyter on Windows):
```powershell
python -m src.train yolov8n_std yolov8s_std yolov8n_env yolov8s_env
```
Quick smoke test before the long runs: `$env:INDOSIGN_EPOCHS=2; python -m src.train yolov8n_std`

## App
```powershell
pip install -r app/requirements-app.txt      # 
streamlit run app/app.py
# optional: protect the Review tab
$env:INDOSIGN_ADMIN_PASSWORD="choose-something"
```
Flow: upload → detection → per-box verdict (Correct / Wrong class / Not a sign), box editing, add missed signs, low-confidence flags,
sign category + meaning → consent → stored as **pending** → admin approves → export to YOLO (`app/data/verified_export`).
Fill in `app/sign_info.json` (category/meaning/description per class) — notebook 02 creates a skeleton with *guessed* categories.
