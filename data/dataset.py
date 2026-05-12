"""
Data Pipeline for Skin Disease Detection
─────────────────────────────────────────
Supports:
  • HAM10000 / ISIC-format CSV + image folders
  • Strong augmentation for training (dermoscopy + clinical images)
  • Test-Time Augmentation (TTA)

Expected folder layout
───────────────────────
data/
  ├── HAM10000_metadata.csv   (columns: image_id, dx, dx_type, age, sex, localization)
  ├── images/
  │   ├── ISIC_0024306.jpg
  │   └── ...
  └── splits/
      ├── train.csv
      ├── val.csv
      └── test.csv
"""

import os
import random
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from models.skin_model import DISEASE_CLASSES

# ── Abbreviation → class index ────────────────────────────────────────────────
ABBR_TO_IDX: Dict[str, int] = {
    v["abbr"]: k for k, v in DISEASE_CLASSES.items()
}

# ── Image statistics (ImageNet – used for transfer learning) ──────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

IMAGE_SIZE = 300  # EfficientNetB3 native resolution


# ══════════════════════════════════════════════════════════════════════════════
# Custom augmentations
# ══════════════════════════════════════════════════════════════════════════════

class RandomHairAugmentation:
    """Overlays synthetic hair-like lines to simulate dermoscopy artifacts."""
    def __init__(self, prob: float = 0.3):
        self.prob = prob

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.prob:
            return img
        from PIL import ImageDraw
        img = img.copy()
        draw = ImageDraw.Draw(img)
        w, h = img.size
        for _ in range(random.randint(3, 12)):
            x0 = random.randint(0, w)
            y0 = random.randint(0, h)
            x1 = x0 + random.randint(-80, 80)
            y1 = y0 + random.randint(-80, 80)
            color = (random.randint(0, 60),) * 3
            width = random.randint(1, 2)
            draw.line([(x0, y0), (x1, y1)], fill=color, width=width)
        return img


class RandomCircleCrop:
    """Simulates vignette / circular dermoscope frame."""
    def __init__(self, prob: float = 0.2):
        self.prob = prob

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.prob:
            return img
        import numpy as np
        arr = np.array(img)
        h, w = arr.shape[:2]
        cx, cy = w // 2, h // 2
        r = min(cx, cy) * random.uniform(0.85, 0.95)
        Y, X = np.ogrid[:h, :w]
        mask = (X - cx) ** 2 + (Y - cy) ** 2 > r ** 2
        arr[mask] = 0
        return Image.fromarray(arr)


# ══════════════════════════════════════════════════════════════════════════════
# Transform pipelines
# ══════════════════════════════════════════════════════════════════════════════

def get_train_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=30),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        RandomHairAugmentation(prob=0.3),
        RandomCircleCrop(prob=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    ])


def get_val_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_tta_transforms(n_augments: int = 5) -> List[transforms.Compose]:
    """Test-Time Augmentation: returns a list of slightly varied transforms."""
    base = [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    tta_list = [transforms.Compose(base)]  # original
    for _ in range(n_augments - 1):
        tta_list.append(transforms.Compose([
            transforms.Resize((IMAGE_SIZE + 20, IMAGE_SIZE + 20)),
            transforms.RandomCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]))
    return tta_list


# ══════════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════════

class SkinDiseaseDataset(Dataset):
    """
    Args:
        csv_path   : Path to split CSV with columns [image_id, dx]
        images_dir : Directory containing all images
        transform  : torchvision transforms
        abbr_col   : column name for the disease abbreviation (default 'dx')
        img_col    : column name for the image id (default 'image_id')
        ext        : image file extension (default '.jpg')
    """

    def __init__(
        self,
        csv_path: str,
        images_dir: str,
        transform: Optional[transforms.Compose] = None,
        abbr_col: str = "dx",
        img_col: str = "image_id",
        ext: str = ".jpg",
    ):
        self.df         = pd.read_csv(csv_path)
        self.images_dir = Path(images_dir)
        self.transform  = transform or get_val_transforms()
        self.abbr_col   = abbr_col
        self.img_col    = img_col
        self.ext        = ext

        # Map abbreviations to indices; drop unknowns
        self.df["label"] = self.df[abbr_col].map(ABBR_TO_IDX)
        unknown = self.df["label"].isna().sum()
        if unknown:
            print(f"[!] Dropping {unknown} rows with unknown disease abbreviation.")
        self.df = self.df.dropna(subset=["label"]).reset_index(drop=True)
        self.df["label"] = self.df["label"].astype(int)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row   = self.df.iloc[idx]
        label = int(row["label"])
        path  = self.images_dir / (str(row[self.img_col]) + self.ext)

        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)

        return img, label

    def get_class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights for imbalanced classes."""
        counts = self.df["label"].value_counts().sort_index()
        weights = 1.0 / counts.values.astype(float)
        weights /= weights.sum()
        return torch.FloatTensor(weights)

    def get_sample_weights(self) -> torch.Tensor:
        """Per-sample weights for WeightedRandomSampler."""
        class_weights = self.get_class_weights()
        sample_weights = torch.FloatTensor(
            [class_weights[lbl] for lbl in self.df["label"]]
        )
        return sample_weights


# ══════════════════════════════════════════════════════════════════════════════
# DataLoader factory
# ══════════════════════════════════════════════════════════════════════════════

def build_dataloaders(
    train_csv: str,
    val_csv: str,
    images_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    use_weighted_sampler: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Returns (train_loader, val_loader)."""

    train_ds = SkinDiseaseDataset(train_csv, images_dir, get_train_transforms())
    val_ds   = SkinDiseaseDataset(val_csv,   images_dir, get_val_transforms())

    if use_weighted_sampler:
        sample_weights = train_ds.get_sample_weights()
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=True
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=True
        )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader
