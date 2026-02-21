# SMART PROJECT - Plant Disease Detection (MobileNetV2 + Flask)

## 1. Required software

- [Anaconda Navigator](https://anaconda.org/anaconda/anaconda-navigator)
- Python 3.9+ (recommended via Anaconda environment)

## 2. Required Python packages

- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
- `scipy`
- `seaborn`
- `tensorflow`
- `Flask`
- `Pillow`

Install manually (Anaconda Prompt as Administrator on Windows):

```bash
pip install numpy
pip install pandas
pip install scikit-learn
pip install matplotlib
pip install scipy
pip install seaborn
pip install tensorflow
pip install Flask
pip install Pillow
```

Or install everything at once:

```bash
pip install -r requirements.txt
```

## 3. Project structure

```text
SMART PROJECT/
  app/
    main.py
  src/
    prepare_dataset.py
    explore_dataset.py
    train.py
    evaluate.py
  templates/
    index.html
  static/
    css/style.css
    uploads/
  data/
    New Plant Diseases Dataset(Augmented)/
    processed/
  models/
  reports/
```

## 4. Data collection and preprocessing

1. Download the New Plant Diseases Dataset and place it under:
   - `data/New Plant Diseases Dataset(Augmented)`
2. Prepare/organize data into training and validation folders:

```bash
python src/prepare_dataset.py
```

This script:
- Detects existing `train`/`valid` split if present
- Or creates a split (default `80/20`) if needed
- Saves dataset summary to `reports/dataset_summary.json`

## 5. Data exploration and visualization

```bash
python src/explore_dataset.py
```

Outputs:
- `reports/class_distribution.png`
- `reports/sample_images.png`

Note: Dataset-level augmentation is already assumed in the source dataset.

## 6. Model building and training

Model: **Transfer learning using MobileNetV2**
- Import necessary libraries
- Load pre-trained MobileNetV2 (ImageNet weights)
- Fine-tune top layers
- Compile with Adam + categorical cross-entropy
- Use callbacks:
  - Early stopping
  - Learning rate reduction
  - Best model checkpoint

Run training:

```bash
python src/train.py --epochs 20 --batch-size 32
```

Outputs:
- Best model: `models/best_mobilenetv2.keras`
- Class mapping: `models/class_names.json`, `models/class_indices.json`
- Training history: `reports/train_history.json`
- Training logs: `reports/training_log.csv`
- Training plots: `reports/training_metrics.png`

## 7. Model evaluation

```bash
python src/evaluate.py
```

Outputs:
- `reports/evaluation_metrics.json`
- `reports/classification_report.txt`
- `reports/confusion_matrix.png`

## 8. Flask application development

### Backend
- `app/main.py` loads trained model and predicts class for uploaded image.

### Frontend
- `templates/index.html` provides upload interface.
- `static/css/style.css` styles the UI.

Run web app:

```bash
python app/main.py
```

Then open:
- `http://127.0.0.1:5000`

## 9. End-to-end workflow

```bash
pip install -r requirements.txt
python src/prepare_dataset.py
python src/explore_dataset.py
python src/train.py
python src/evaluate.py
python app/main.py
```

## 10. Malaria Multi-Model Training (CustomCNN, MobileNetV2, EfficientNetB0)

Place malaria zips at:
- `data/parasitized.zip`
- `data/uninfected.zip`

Run:

```bash
python src/train_malaria_models.py --epochs 40 --img-size 128 --batch-size 32
```

This script will:
- Extract zips into `data/malaria/Parasitized` and `data/malaria/Uninfected`
- Train and evaluate all three models
- Compare validation accuracy and ROC AUC
- Save best checkpoint as `models/best_malaria_model_fixed.keras` (correct format, not `.pkl`)
- Save reports/plots in `reports/malaria`

## 11. Malaria Flask Backend (`app.py`)

Run the backend from project root:

```bash
python app.py
```

Notes:
- Model discovery checks these locations: current working directory, project root, and `models/` folder.
- API routes:
  - `GET /`
  - `POST /predict` (multipart form field name: `file`)
  - `GET /health`
- If your model label encoding is reversed, run with `SWAP_LABELS=1`:

```bash
SWAP_LABELS=1 python app.py
```

If `python app.py` crashes with a segmentation fault while importing TensorFlow (common on Python 3.13 + macOS ARM), create a compatible environment:

```bash
conda create -n malaria311 python=3.11 -y
conda activate malaria311
pip install tensorflow-macos tensorflow-metal flask numpy pillow
python app.py
```
