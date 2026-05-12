"""
Inference Engine – Skin Disease Detector
─────────────────────────────────────────
Provides:
  • Single-image prediction (with optional TTA)
  • Batch prediction from a folder
  • Grad-CAM heatmap generation
  • Simple CLI

Usage:
    # Single image
    python inference.py --image path/to/skin.jpg --checkpoint outputs/best_model.pth

    # Batch folder
    python inference.py --image_dir path/to/images/ --checkpoint outputs/best_model.pth \
                        --output_csv results.csv

    # With Grad-CAM heatmap saved
    python inference.py --image path/to/skin.jpg --checkpoint outputs/best_model.pth \
                        --gradcam --save_heatmap heatmap.png
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Optional, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

from models.skin_model import build_model, DISEASE_CLASSES
from data.dataset import get_val_transforms, get_tta_transforms


# ══════════════════════════════════════════════════════════════════════════════
# Preprocessor
# ══════════════════════════════════════════════════════════════════════════════

def load_image(image_path: str) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    return img


def preprocess(img: Image.Image, device: torch.device) -> torch.Tensor:
    t = get_val_transforms()
    return t(img).unsqueeze(0).to(device)


# ══════════════════════════════════════════════════════════════════════════════
# Grad-CAM
# ══════════════════════════════════════════════════════════════════════════════

class GradCAM:
    """
    Gradient-weighted Class Activation Map using the last conv block
    of the EfficientNet backbone.
    """

    def __init__(self, model):
        self.model        = model
        self.activations  = None
        self.gradients    = None
        self._register_hooks()

    def _register_hooks(self):
        # Target: last MBConv block in EfficientNet features
        target_layer = self.model.features[-1]

        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def generate(
        self,
        img_tensor: torch.Tensor,
        class_idx:  Optional[int] = None,
    ) -> np.ndarray:
        self.model.eval()
        img_tensor = img_tensor.requires_grad_(True)

        out = self.model(img_tensor)
        logits = out["logits"]

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        # Global average pool the gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam     = F.relu(cam)

        # Normalise to [0, 1]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize to input size
        cam = F.interpolate(cam, size=(img_tensor.shape[2], img_tensor.shape[3]),
                            mode="bilinear", align_corners=False)
        return cam.squeeze().cpu().numpy()


def overlay_heatmap(
    original_img: Image.Image,
    cam: np.ndarray,
    alpha: float = 0.5,
) -> Image.Image:
    """Overlays a jet-colormap CAM on the original image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    original_np = np.array(original_img.resize((cam.shape[1], cam.shape[0])))
    colormap    = plt.cm.jet(cam)[..., :3]  # RGBA → RGB
    colormap    = (colormap * 255).astype(np.uint8)

    overlay = ((1 - alpha) * original_np + alpha * colormap).astype(np.uint8)
    return Image.fromarray(overlay)


# ══════════════════════════════════════════════════════════════════════════════
# Predictor
# ══════════════════════════════════════════════════════════════════════════════

class SkinDiseasePredictor:
    """
    High-level inference class.
    Supports single images, TTA, and optional Grad-CAM.
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[torch.device] = None,
        use_tta: bool = False,
        n_tta: int = 5,
    ):
        self.device  = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_tta = use_tta
        self.n_tta   = n_tta

        self.model = build_model(
            pretrained       = False,
            checkpoint_path  = checkpoint_path,
            device           = self.device,
        )
        self.model.eval()

        self.gradcam = GradCAM(self.model)

    @torch.no_grad()
    def _predict_single_transform(self, img: Image.Image) -> torch.Tensor:
        """Returns softmax probabilities for one transform."""
        tensor = preprocess(img, self.device)
        out    = self.model(tensor)
        return out["probabilities"]

    def predict(
        self,
        image_path: str,
        top_k: int = 3,
    ) -> dict:
        """
        Returns a result dict:
          {
            "image": str,
            "top_prediction": {...},
            "top3": [...],
            "raw_probs": [...],
            "tta_used": bool,
          }
        """
        img = load_image(image_path)

        if self.use_tta:
            tta_transforms = get_tta_transforms(self.n_tta)
            probs_list = []
            for t in tta_transforms:
                tensor = t(img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    out = self.model(tensor)
                probs_list.append(out["probabilities"])
            probs = torch.stack(probs_list).mean(dim=0)
        else:
            probs = self._predict_single_transform(img)

        top_k_probs, top_k_idx = torch.topk(probs, k=min(top_k, len(DISEASE_CLASSES)), dim=1)

        top_predictions = []
        for prob, idx in zip(top_k_probs[0].tolist(), top_k_idx[0].tolist()):
            info = DISEASE_CLASSES[idx]
            top_predictions.append({
                "class_id":     idx,
                "disease":      info["name"],
                "abbreviation": info["abbr"],
                "confidence":   round(prob * 100, 2),
                "severity":     info["severity"],
            })

        return {
            "image":          str(image_path),
            "top_prediction": top_predictions[0],
            "top_k":          top_predictions,
            "raw_probs":      probs[0].tolist(),
            "tta_used":       self.use_tta,
        }

    def predict_with_gradcam(
        self,
        image_path: str,
        save_heatmap_path: Optional[str] = None,
    ) -> dict:
        """Predict + generate Grad-CAM heatmap."""
        result = self.predict(image_path)

        img       = load_image(image_path)
        tensor    = preprocess(img, self.device).requires_grad_(True)
        class_idx = result["top_prediction"]["class_idx"] if "class_idx" in result["top_prediction"] \
                    else result["top_prediction"]["class_id"]

        cam     = self.gradcam.generate(tensor, class_idx=class_idx)
        overlay = overlay_heatmap(img, cam)

        result["gradcam"] = {
            "cam_array":    cam.tolist(),
            "heatmap_saved": None,
        }

        if save_heatmap_path:
            overlay.save(save_heatmap_path)
            result["gradcam"]["heatmap_saved"] = save_heatmap_path
            print(f"[✓] Heatmap saved → {save_heatmap_path}")

        return result

    def predict_batch(
        self,
        image_dir: str,
        extensions: tuple = (".jpg", ".jpeg", ".png", ".bmp"),
        output_csv: Optional[str] = None,
    ) -> List[dict]:
        """Run inference on all images in a folder."""
        image_paths = sorted([
            p for p in Path(image_dir).iterdir()
            if p.suffix.lower() in extensions
        ])
        print(f"[Batch] Found {len(image_paths)} images in {image_dir}")

        results = []
        for i, path in enumerate(image_paths, 1):
            try:
                r = self.predict(str(path))
                results.append(r)
                top = r["top_prediction"]
                print(
                    f"  [{i:4d}/{len(image_paths)}] {path.name:40s} → "
                    f"{top['disease']:30s} ({top['confidence']:5.1f}%)  [{top['severity']}]"
                )
            except Exception as e:
                print(f"  [!] Error on {path.name}: {e}")
                results.append({"image": str(path), "error": str(e)})

        if output_csv:
            _write_csv(results, output_csv)
            print(f"[✓] Results saved → {output_csv}")

        return results


# ══════════════════════════════════════════════════════════════════════════════
# CSV writer
# ══════════════════════════════════════════════════════════════════════════════

def _write_csv(results: List[dict], path: str):
    fieldnames = [
        "image", "disease", "abbreviation",
        "confidence", "severity", "tta_used", "error",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            if "error" in r:
                writer.writerow({"image": r["image"], "error": r["error"]})
            else:
                top = r["top_prediction"]
                writer.writerow({
                    "image":        r["image"],
                    "disease":      top["disease"],
                    "abbreviation": top["abbreviation"],
                    "confidence":   top["confidence"],
                    "severity":     top["severity"],
                    "tta_used":     r.get("tta_used", False),
                })


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Skin Disease Inference")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image",      help="Single image path")
    src.add_argument("--image_dir",  help="Folder of images for batch prediction")

    p.add_argument("--checkpoint",   required=True, help="Path to best_model.pth")
    p.add_argument("--tta",          action="store_true", help="Use Test-Time Augmentation")
    p.add_argument("--n_tta",        type=int, default=5)
    p.add_argument("--gradcam",      action="store_true", help="Generate Grad-CAM heatmap")
    p.add_argument("--save_heatmap", default=None, help="Path to save heatmap image")
    p.add_argument("--output_csv",   default=None, help="CSV output for batch mode")
    p.add_argument("--top_k",        type=int, default=3)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    predictor = SkinDiseasePredictor(
        checkpoint_path = args.checkpoint,
        use_tta         = args.tta,
        n_tta           = args.n_tta,
    )

    if args.image:
        if args.gradcam:
            result = predictor.predict_with_gradcam(
                args.image, save_heatmap_path=args.save_heatmap
            )
        else:
            result = predictor.predict(args.image, top_k=args.top_k)

        print("\n" + "═" * 50)
        print(f"  Image : {result['image']}")
        print(f"  Result: {result['top_prediction']['disease']}")
        print(f"  Conf  : {result['top_prediction']['confidence']}%")
        print(f"  Sev   : {result['top_prediction']['severity'].upper()}")
        print("\n  Top-K Predictions:")
        for r in result["top_k"]:
            print(f"    {r['disease']:30s} {r['confidence']:5.1f}%  [{r['severity']}]")
        print("═" * 50)

    elif args.image_dir:
        predictor.predict_batch(
            image_dir  = args.image_dir,
            output_csv = args.output_csv,
        )
