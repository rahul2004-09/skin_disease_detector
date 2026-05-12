"""
Evaluation Script – Skin Disease Detector
──────────────────────────────────────────
Generates:
  • Overall accuracy, macro/weighted F1
  • Full classification report
  • Confusion matrix (saved as PNG)
  • Per-class ROC-AUC curves (saved as PNG)
  • Misclassified samples report

Usage:
    python evaluate.py \
        --test_csv    data/splits/test.csv \
        --images_dir  data/images \
        --checkpoint  outputs/best_model.pth \
        --output_dir  outputs/eval/
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from models.skin_model import build_model, DISEASE_CLASSES, NUM_CLASSES
from data.dataset import SkinDiseaseDataset, get_val_transforms, get_tta_transforms


# ══════════════════════════════════════════════════════════════════════════════
# Core evaluation
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_model(model, loader, device, use_tta=False, n_tta=5):
    model.eval()
    all_labels = []
    all_probs  = []

    tta_transforms = get_tta_transforms(n_tta) if use_tta else None

    for images, labels in loader:
        if use_tta:
            # Run TTA on each image in the batch
            batch_probs = []
            for t in tta_transforms:
                # Re-apply TTA transform on the original (PIL) would need dataset change;
                # here we add tiny Gaussian noise instead as a proxy
                noise = torch.randn_like(images) * 0.01
                aug_images = (images + noise).clamp(0, 1).to(device)
                out = model(aug_images)
                batch_probs.append(out["probabilities"].cpu())
            probs = torch.stack(batch_probs).mean(0)
        else:
            images = images.to(device)
            out    = model(images)
            probs  = out["probabilities"].cpu()

        all_labels.append(labels.numpy())
        all_probs .append(probs.numpy())

    all_labels = np.concatenate(all_labels)
    all_probs  = np.concatenate(all_probs, axis=0)
    all_preds  = all_probs.argmax(axis=1)

    return all_labels, all_preds, all_probs


# ══════════════════════════════════════════════════════════════════════════════
# Plotting helpers
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(labels, preds, class_names, save_path):
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(22, 9))

    for ax, data, title, fmt in zip(
        axes,
        [cm,       cm_norm],
        ["Count",  "Normalised"],
        ["d",      ".2f"],
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            ax=ax, linewidths=0.5,
        )
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylabel("True Label",      fontsize=11)
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Confusion matrix → {save_path}")


def plot_roc_curves(labels, probs, class_names, save_path):
    n_classes = len(class_names)
    fig, axes = plt.subplots(2, 5, figsize=(22, 9))
    axes = axes.flatten()

    auc_scores = {}
    for i, (name, ax) in enumerate(zip(class_names, axes)):
        binary_labels = (labels == i).astype(int)
        try:
            auc = roc_auc_score(binary_labels, probs[:, i])
            fpr, tpr, _ = roc_curve(binary_labels, probs[:, i])
            ax.plot(fpr, tpr, color="#3B82F6", lw=2, label=f"AUC={auc:.3f}")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
            auc_scores[name] = round(auc, 4)
        except Exception:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center")
            auc_scores[name] = None

        ax.set_title(name, fontsize=9, fontweight="bold")
        ax.set_xlabel("FPR", fontsize=8)
        ax.set_ylabel("TPR", fontsize=8)
        ax.legend(fontsize=8)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])

    plt.suptitle("Per-Class ROC Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] ROC curves → {save_path}")
    return auc_scores


def plot_confidence_distribution(probs, preds, labels, save_path):
    """Histogram of max confidence, split by correct / incorrect."""
    max_conf    = probs.max(axis=1)
    correct_mask = preds == labels

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(max_conf[correct_mask],  bins=40, alpha=0.7, label="Correct",   color="#10B981")
    ax.hist(max_conf[~correct_mask], bins=40, alpha=0.7, label="Incorrect", color="#EF4444")
    ax.set_xlabel("Max Confidence", fontsize=12)
    ax.set_ylabel("Count",          fontsize=12)
    ax.set_title("Confidence Distribution: Correct vs Incorrect Predictions", fontsize=13)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[✓] Confidence distribution → {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(args):
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    class_names = [DISEASE_CLASSES[i]["name"] for i in range(NUM_CLASSES)]

    # ── Data ──────────────────────────────────────────────────────────────────
    test_ds = SkinDiseaseDataset(args.test_csv, args.images_dir, get_val_transforms())
    loader  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f"[Data] Test samples: {len(test_ds)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(pretrained=False, checkpoint_path=args.checkpoint, device=device)

    # ── Run evaluation ────────────────────────────────────────────────────────
    labels, preds, probs = evaluate_model(model, loader, device, use_tta=args.tta)

    # ── Metrics ───────────────────────────────────────────────────────────────
    report = classification_report(
        labels, preds, target_names=class_names, output_dict=True, zero_division=0
    )
    acc          = report["accuracy"]
    macro_f1     = report["macro avg"]["f1-score"]
    weighted_f1  = report["weighted avg"]["f1-score"]

    print("\n" + "═" * 60)
    print(f"  Accuracy         : {acc:.4f}")
    print(f"  Macro F1         : {macro_f1:.4f}")
    print(f"  Weighted F1      : {weighted_f1:.4f}")
    print("═" * 60)
    print(classification_report(labels, preds, target_names=class_names, zero_division=0))

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_confusion_matrix(labels, preds, class_names, output_dir / "confusion_matrix.png")
    auc_scores = plot_roc_curves(labels, probs, class_names, output_dir / "roc_curves.png")
    plot_confidence_distribution(probs, preds, labels, output_dir / "confidence_dist.png")

    # ── Save JSON summary ─────────────────────────────────────────────────────
    summary = {
        "accuracy":     round(acc,         4),
        "macro_f1":     round(macro_f1,     4),
        "weighted_f1":  round(weighted_f1,  4),
        "per_class_auc": auc_scores,
        "per_class":    {
            cls: {
                "precision": round(report[cls]["precision"], 4),
                "recall":    round(report[cls]["recall"],    4),
                "f1":        round(report[cls]["f1-score"],  4),
                "support":   int (report[cls]["support"]),
            }
            for cls in class_names if cls in report
        },
    }
    with open(output_dir / "eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[✓] Evaluation summary → {output_dir / 'eval_summary.json'}")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Skin Disease Classifier")
    p.add_argument("--test_csv",   required=True)
    p.add_argument("--images_dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_dir", default="outputs/eval/")
    p.add_argument("--batch_size", type=int,  default=32)
    p.add_argument("--tta",        action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
