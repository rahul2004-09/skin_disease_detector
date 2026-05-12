# 🩺 Skin Disease Detection — ML Model

An end-to-end deep learning system for detecting **10 skin diseases** from images, built on **EfficientNetB3** with transfer learning.

---

## Detectable Conditions

| # | Disease | Abbreviation | Severity |
|---|---------|-------------|---------|
| 0 | Actinic Keratosis | `akiec` | ⚠️ Moderate |
| 1 | Basal Cell Carcinoma | `bcc` | 🔴 High |
| 2 | Benign Keratosis | `bkl` | 🟢 Low |
| 3 | Dermatofibroma | `df` | 🟢 Low |
| 4 | **Melanoma** | `mel` | 🟣 **Critical** |
| 5 | Melanocytic Nevi (moles) | `nv` | 🟢 Low |
| 6 | Squamous Cell Carcinoma | `scc` | 🔴 High |
| 7 | Tinea / Ringworm | `tin` | ⚠️ Moderate |
| 8 | Psoriasis | `pso` | ⚠️ Moderate |
| 9 | Healthy Skin | `hlt` | ✅ None |

---

## Architecture

```
Input Image (300×300 RGB)
        ↓
EfficientNetB3 Backbone (pretrained ImageNet)
        ↓
Channel Attention (SE Block)
        ↓
Global Average Pooling
        ↓
Classifier Head:
  Dropout(0.4) → Linear(1536→512) → BN → ReLU
  Dropout(0.2) → Linear(512→128)  → ReLU
                 Linear(128→10)
        ↓
Softmax → Top-K Predictions
```

**Training features:**
- Focal Loss (γ=2, α=0.25) for class imbalance
- Label smoothing (ε=0.1)
- Cosine Annealing LR with warm restarts
- Mixed-precision training (AMP)
- Weighted random sampling
- Custom dermoscopy augmentations (synthetic hair, vignette)
- Test-Time Augmentation (TTA)
- Grad-CAM heatmap visualisation

---

## Project Structure

```
skin_disease_detector/
├── models/
│   └── skin_model.py       # EfficientNetB3 + attention + classifier head
├── data/
│   └── dataset.py          # Dataset, augmentations, DataLoader factory
├── utils/
│   └── prepare_data.py     # HAM10000 CSV → train/val/test splits
├── train.py                # Training loop (Focal Loss, AMP, early stopping)
├── inference.py            # Single image, batch, Grad-CAM
├── evaluate.py             # Confusion matrix, ROC curves, per-class metrics
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

Get the **HAM10000** dataset from Kaggle:
> https://www.kaggle.com/datasets/kmader/skin-lesion-analysis-toward-melanoma-detection

Place files as:
```
data/
  HAM10000_metadata.csv
  images/
    ISIC_0024306.jpg
    ISIC_0024307.jpg
    ...
```

### 3. Prepare splits

```bash
python utils/prepare_data.py \
    --metadata   data/HAM10000_metadata.csv \
    --images_dir data/images \
    --output_dir data/splits
```

### 4. Train

```bash
python train.py \
    --train_csv  data/splits/train.csv \
    --val_csv    data/splits/val.csv \
    --images_dir data/images \
    --epochs     50 \
    --batch_size 32 \
    --lr         1e-4 \
    --output_dir outputs/
```

The best checkpoint is saved to `outputs/best_model.pth`.

### 5. Evaluate

```bash
python evaluate.py \
    --test_csv   data/splits/test.csv \
    --images_dir data/images \
    --checkpoint outputs/best_model.pth \
    --output_dir outputs/eval/
```

Outputs:
- `eval_summary.json` — accuracy, F1, per-class AUC
- `confusion_matrix.png`
- `roc_curves.png`
- `confidence_dist.png`

---

## Inference

### Single image

```bash
python inference.py \
    --image      path/to/skin.jpg \
    --checkpoint outputs/best_model.pth
```

### Single image + Grad-CAM heatmap

```bash
python inference.py \
    --image       path/to/skin.jpg \
    --checkpoint  outputs/best_model.pth \
    --gradcam \
    --save_heatmap heatmap.png
```

### Batch folder

```bash
python inference.py \
    --image_dir  path/to/images/ \
    --checkpoint outputs/best_model.pth \
    --output_csv results.csv
```

### Python API

```python
from inference import SkinDiseasePredictor

predictor = SkinDiseasePredictor(
    checkpoint_path="outputs/best_model.pth",
    use_tta=True,       # Test-Time Augmentation for better accuracy
    n_tta=5,
)

result = predictor.predict("skin_image.jpg", top_k=3)

print(result["top_prediction"])
# {
#   "disease":      "Melanoma",
#   "abbreviation": "mel",
#   "confidence":   87.4,
#   "severity":     "critical"
# }

print(result["top_k"])   # top-3 predictions
```

---

## Using Your Own Dataset

Your CSV must have at minimum:
- `image_id` — filename without extension
- `dx` — disease abbreviation (see table above)

To add new classes, update `DISEASE_CLASSES` in `models/skin_model.py` and `ABBR_TO_IDX` in `data/dataset.py`.

---

## Expected Performance (HAM10000)

| Metric | Value |
|--------|-------|
| Test Accuracy | ~88–92% |
| Macro F1 | ~82–87% |
| Melanoma AUC | ~0.94+ |

*(Results vary by split and training duration)*

---

## ⚠️ Medical Disclaimer

This model is for **research and educational purposes only**. It is **not a medical device** and should **not** be used for clinical diagnosis. Always consult a qualified dermatologist for any skin concerns.

---

## License

MIT License. See `LICENSE` for details.
