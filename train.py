"""
Training Script – Skin Disease Detector
────────────────────────────────────────
Features:
  • Mixed-precision training (torch.amp)
  • Cosine LR schedule with warm-up
  • Focal Loss for class imbalance
  • Label smoothing
  • Gradient clipping
  • Early stopping
  • Best-model checkpointing
  • Per-epoch metrics (accuracy, macro F1, per-class recall)

Usage:
    python train.py \
        --train_csv  data/splits/train.csv \
        --val_csv    data/splits/val.csv \
        --images_dir data/images \
        --epochs     50 \
        --batch_size 32 \
        --lr         1e-4 \
        --output_dir outputs/
"""

import os
import argparse
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from sklearn.metrics import f1_score, classification_report, confusion_matrix

from models.skin_model import build_model, DISEASE_CLASSES, NUM_CLASSES
from data.dataset import build_dataloaders


# ══════════════════════════════════════════════════════════════════════════════
# Losses
# ══════════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    FL(pt) = -alpha * (1 - pt)^gamma * log(pt)
    """
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.25,
        label_smoothing: float = 0.1,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.gamma           = gamma
        self.alpha           = alpha
        self.label_smoothing = label_smoothing
        self.num_classes     = num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Label smoothing
        with torch.no_grad():
            smooth_targets = torch.full_like(
                logits, self.label_smoothing / (self.num_classes - 1)
            )
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        log_probs = torch.log_softmax(logits, dim=1)
        probs     = log_probs.exp()

        focal_weight = (1 - probs) ** self.gamma
        loss = -(self.alpha * focal_weight * smooth_targets * log_probs).sum(dim=1)
        return loss.mean()


# ══════════════════════════════════════════════════════════════════════════════
# Metrics helper
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(
    all_labels: np.ndarray,
    all_preds:  np.ndarray,
) -> Dict[str, float]:
    acc     = (all_preds == all_labels).mean()
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    return {"acc": acc, "macro_f1": macro_f1, "weighted_f1": weighted_f1}


# ══════════════════════════════════════════════════════════════════════════════
# Train / Validation epoch
# ══════════════════════════════════════════════════════════════════════════════

def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    is_train: bool,
    grad_clip: float = 1.0,
) -> Tuple[float, Dict]:
    model.train() if is_train else model.eval()

    total_loss   = 0.0
    all_labels:  list = []
    all_preds:   list = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with autocast(enabled=(device.type == "cuda")):
                out    = model(images)
                loss   = criterion(out["logits"], labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item() * images.size(0)
            preds = out["logits"].argmax(dim=1).cpu().numpy()
            all_preds .extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    metrics  = compute_metrics(np.array(all_labels), np.array(all_preds))
    return avg_loss, metrics


# ══════════════════════════════════════════════════════════════════════════════
# Main training loop
# ══════════════════════════════════════════════════════════════════════════════

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader = build_dataloaders(
        train_csv    = args.train_csv,
        val_csv      = args.val_csv,
        images_dir   = args.images_dir,
        batch_size   = args.batch_size,
        num_workers  = args.num_workers,
    )
    print(f"[Data] Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(pretrained=True, device=device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Trainable params: {total_params:,}")

    # ── Loss ──────────────────────────────────────────────────────────────────
    criterion = FocalLoss(gamma=2.0, alpha=0.25, label_smoothing=0.1)

    # ── Optimizer: two param groups (backbone lower LR) ───────────────────────
    backbone_params    = list(model.features.parameters())
    classifier_params  = list(model.classifier.parameters()) + \
                         list(model.attention.parameters())

    optimizer = optim.AdamW([
        {"params": backbone_params,   "lr": args.lr * 0.1},
        {"params": classifier_params, "lr": args.lr},
    ], weight_decay=args.weight_decay)

    # ── LR Scheduler (cosine warm-restarts) ───────────────────────────────────
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-7)

    scaler = GradScaler(enabled=(device.type == "cuda"))

    # ── Training state ────────────────────────────────────────────────────────
    best_val_f1   = 0.0
    patience_cnt  = 0
    history       = []

    print("\n" + "═" * 70)
    print(f"  Starting training for {args.epochs} epochs")
    print("═" * 70)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_metrics = run_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, is_train=True, grad_clip=args.grad_clip,
        )
        val_loss, val_metrics = run_epoch(
            model, val_loader, criterion, optimizer, scaler,
            device, is_train=False,
        )

        scheduler.step(epoch)
        elapsed = time.time() - t0

        log = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss":   round(val_loss, 4),
            **{f"train_{k}": round(v, 4) for k, v in train_metrics.items()},
            **{f"val_{k}":   round(v, 4) for k, v in val_metrics.items()},
        }
        history.append(log)

        print(
            f"Ep {epoch:03d}/{args.epochs} | "
            f"T-Loss {train_loss:.4f} | V-Loss {val_loss:.4f} | "
            f"T-Acc {train_metrics['acc']:.3f} | V-Acc {val_metrics['acc']:.3f} | "
            f"V-F1 {val_metrics['macro_f1']:.3f} | "
            f"LR {optimizer.param_groups[1]['lr']:.2e} | "
            f"{elapsed:.1f}s"
        )

        # ── Checkpoint ────────────────────────────────────────────────────────
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1  = val_metrics["macro_f1"]
            patience_cnt = 0
            ckpt_path = output_dir / "best_model.pth"
            torch.save({
                "epoch":            epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1":     best_val_f1,
                "val_acc":          val_metrics["acc"],
                "num_classes":      NUM_CLASSES,
                "classes":          DISEASE_CLASSES,
            }, ckpt_path)
            print(f"  ✓ Saved best model → {ckpt_path}  (F1={best_val_f1:.4f})")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"\n[Early stopping] No improvement for {args.patience} epochs.")
                break

    # ── Final report ──────────────────────────────────────────────────────────
    print("\n" + "═" * 70)
    print(f"  Training complete. Best Val Macro-F1: {best_val_f1:.4f}")
    print("═" * 70)

    # Save training history
    import json
    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"[✓] Training history saved → {output_dir / 'training_history.json'}")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Train Skin Disease Classifier")
    p.add_argument("--train_csv",   required=True)
    p.add_argument("--val_csv",     required=True)
    p.add_argument("--images_dir",  required=True)
    p.add_argument("--epochs",      type=int,   default=50)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--weight_decay",type=float, default=1e-4)
    p.add_argument("--grad_clip",   type=float, default=1.0)
    p.add_argument("--patience",    type=int,   default=10)
    p.add_argument("--num_workers", type=int,   default=4)
    p.add_argument("--output_dir",  default="outputs/")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
