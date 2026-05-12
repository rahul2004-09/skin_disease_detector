"""
Dataset Preparation Utility
────────────────────────────
Converts the raw HAM10000 metadata CSV into stratified train/val/test splits.

Download the dataset from:
  https://www.kaggle.com/datasets/kmader/skin-lesion-analysis-toward-melanoma-detection
  (HAM10000_metadata.csv  +  HAM10000_images_part_1/2.zip)

Usage:
    python utils/prepare_data.py \
        --metadata  data/HAM10000_metadata.csv \
        --images_dir data/images \
        --output_dir data/splits
"""

import argparse
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


# Map original HAM10000 labels to our abbreviations
HAM_TO_ABBR = {
    "akiec": "akiec",
    "bcc":   "bcc",
    "bkl":   "bkl",
    "df":    "df",
    "mel":   "mel",
    "nv":    "nv",
    "vasc":  "hlt",   # vascular lesions → treated as benign/healthy-ish
}


def prepare_splits(metadata_path: str, images_dir: str, output_dir: str):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(metadata_path)
    print(f"[Raw] Total samples: {len(df)}")
    print(f"[Raw] Class distribution:\n{df['dx'].value_counts()}\n")

    # Map labels
    df["dx"] = df["dx"].map(HAM_TO_ABBR)
    df = df.dropna(subset=["dx"])

    # Keep only images that actually exist on disk
    images_dir = Path(images_dir)
    df["exists"] = df["image_id"].apply(
        lambda x: (images_dir / f"{x}.jpg").exists()
    )
    missing = (~df["exists"]).sum()
    if missing:
        print(f"[!] {missing} images not found on disk — dropping them.")
    df = df[df["exists"]].drop(columns=["exists"])

    print(f"[Clean] Remaining: {len(df)} samples across {df['dx'].nunique()} classes")

    # ── Stratified split: 70 / 15 / 15 ────────────────────────────────────────
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, rest_idx = next(sss1.split(df, df["dx"]))

    train_df = df.iloc[train_idx]
    rest_df  = df.iloc[rest_idx]

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_idx, test_idx = next(sss2.split(rest_df, rest_df["dx"]))

    val_df  = rest_df.iloc[val_idx]
    test_df = rest_df.iloc[test_idx]

    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out_path = output_dir / f"{name}.csv"
        split_df[["image_id", "dx"]].to_csv(out_path, index=False)
        print(f"[{name:5s}] {len(split_df):5d} samples → {out_path}")

    # Class balance report
    print("\n[Class distribution per split]")
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        counts = split_df["dx"].value_counts().to_dict()
        print(f"  {name}: {counts}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Prepare HAM10000 splits")
    p.add_argument("--metadata",   required=True)
    p.add_argument("--images_dir", required=True)
    p.add_argument("--output_dir", default="data/splits")
    args = p.parse_args()
    prepare_splits(args.metadata, args.images_dir, args.output_dir)
