# IndoSign 🚦

IndoSign is a computer vision web application designed to detect and classify Indonesian traffic signs using YOLOv8. The project aims to support future autonomous vehicle development by improving traffic sign recognition under challenging Indonesian road conditions.

## Features

- **Traffic Sign Detection:** Detect and classify multiple traffic signs within an uploaded image.
- **Environmental Robustness:** Models trained with environmental augmentations, including rain, fog, low lighting, motion blur, faded colors, and partial occlusion.
- **Interactive Annotation:** Draw, edit, and remove bounding boxes directly on the uploaded image.
- **Community Dataset Expansion:** Allow users to contribute images and correct model predictions.
- **Annotation Verification:** Administrator review system for approving or rejecting submitted annotations.
- **Dataset Export:** Export verified annotations in YOLO format for future model training.

## How It Works

1. The user uploads an image containing traffic signs.
2. The trained YOLOv8 model detects and classifies the traffic signs, displaying bounding boxes and confidence scores.
3. The user can correct classifications, redraw bounding boxes, add missed signs, or remove incorrect detections.
4. Corrected annotations can be submitted for administrator verification.
5. Approved submissions contribute to an expandable Indonesian traffic sign dataset for future research and model development.

## Model Development

The project utilizes transfer learning with COCO-pretrained YOLOv8 models and compares four training configurations:

- YOLOv8n Standard
- YOLOv8s Standard
- YOLOv8n Environment-Adapted
- YOLOv8s Environment-Adapted

The models are evaluated based on detection accuracy, environmental robustness, small-sign detection performance, and inference efficiency.

## Repository Structure

```text
IndoSign/
├── app/
│   ├── box_editor/
│   │   └── index.html
│   ├── app.py
│   ├── db.py
│   ├── sign_info.py
│   ├── sign_info.json
│   └── requirements-app.txt
│
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_dataset_standardization.ipynb
│   ├── 03_environmental_augmentation.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_evaluation.ipynb
│
├── src/
├── saved_models/
├── results/
├── check_gpu.py
├── requirements.txt
├── .gitignore
└── README.md
```

| Directory / File | Description |
|---|---|
| `app/` | Streamlit web application, detection interface, interactive bounding-box editor, and database management. |
| `notebooks/` | Complete computer vision research pipeline, from dataset inspection to model evaluation. |
| `src/` | Reusable Python modules for dataset processing, augmentation, training, and evaluation. |
| `saved_models/` | Trained YOLOv8 model weights used for inference and comparison. |
| `results/` | Experimental results, evaluation metrics, visualizations, and training records. |
| `check_gpu.py` | Utility script for verifying CUDA and GPU availability. |
| `requirements.txt` | Python dependencies required for the research pipeline. |

## Research Notebooks

The model development process is organized into five Jupyter Notebooks, following the order of the research methodology.

| Notebook | Description |
|---|---|
| `01_dataset_inspection.ipynb` | Performs exploratory data analysis on the original datasets, including class distribution, image dimensions, annotation quality, and bounding-box characteristics. |
| `02_dataset_standardization.ipynb` | Standardizes class labels, combines datasets, removes duplicate images, validates annotations, and prepares training, validation, and testing subsets. |
| `03_environmental_augmentation.ipynb` | Implements and visualizes environmental transformations that simulate challenging road conditions. Prepares environment-adapted training data and robustness testing datasets. |
| `04_model_training.ipynb` | Fine-tunes pretrained YOLOv8n and YOLOv8s models using standard and environment-adapted datasets. Records training metrics and saves model checkpoints. |
| `05_evaluation.ipynb` | Evaluates and compares all four models using detection metrics, environmental robustness tests, small-sign performance, and inference speed benchmarks. |

The notebooks should be executed sequentially when reproducing the complete model development pipeline.

## Technology Stack

- **Python** – Core programming language
- **PyTorch** – Deep learning and GPU-accelerated training
- **Ultralytics YOLOv8** – Object detection and classification
- **OpenCV** – Image processing
- **Jupyter Notebook** – Data analysis, model training, and evaluation
- **Streamlit** – Web application framework
- **SQLite** – Community submission and annotation storage
- **HTML, CSS, and JavaScript** – Interactive bounding-box editor

## Running the Application

Clone the repository and navigate to the project directory.

Install the application dependencies:

```bash
pip install -r app/requirements-app.txt
```

Launch the Streamlit application:

```bash
streamlit run app/app.py
```

The application uses the pretrained model weights available in the `saved_models/` directory, allowing users to perform traffic sign detection without retraining the models.

Administrator review access is disabled by default unless the `INDOSIGN_ADMIN_PASSWORD` environment variable is configured.

## Datasets

The models were trained using publicly available Indonesian traffic sign datasets from Roboflow Universe.

| Dataset | Source |
|---|---|
| Traffic Sign in Indonesia Detection | [Roboflow Universe](https://universe.roboflow.com/putri-mawaring-wening-lwwcx/traffic-sign-in-indonesia-detection) |
| Train2_Tugas Akhir | [Roboflow Universe](https://universe.roboflow.com/bismillah-eoen6/train2_tugas-akhir) |

The original datasets were cleaned, standardized, and deduplicated before model training. Both datasets are credited to their respective creators.

The datasets are not included in this repository and can be obtained through the links above.

## Future Development

- Further validation using genuine adverse-weather road images.
- Improved semantic class harmonization between datasets.
- Model retraining using verified community-contributed annotations.
- Optimization for resource-constrained and embedded devices.
- Further integration with autonomous vehicle perception systems.

## Disclaimer

IndoSign was developed as an academic computer vision research project. It is intended to support future autonomous vehicle research and is not a production-ready autonomous driving or road safety system.
