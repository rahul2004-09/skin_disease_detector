"""
Skin Disease Detection Model
Architecture: EfficientNetB3 with custom classification head
Detects 10 common skin conditions from dermoscopy/clinical images
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, Tuple, Optional


# 10 skin disease classes (based on HAM10000 + ISIC dataset categories)
DISEASE_CLASSES = {
    0:  {"name": "Actinic Keratosis",       "abbr": "akiec", "severity": "moderate", "color": "#F59E0B"},
    1:  {"name": "Basal Cell Carcinoma",    "abbr": "bcc",   "severity": "high",     "color": "#EF4444"},
    2:  {"name": "Benign Keratosis",        "abbr": "bkl",   "severity": "low",      "color": "#10B981"},
    3:  {"name": "Dermatofibroma",          "abbr": "df",    "severity": "low",      "color": "#10B981"},
    4:  {"name": "Melanoma",                "abbr": "mel",   "severity": "critical", "color": "#7C3AED"},
    5:  {"name": "Melanocytic Nevi",        "abbr": "nv",    "severity": "low",      "color": "#10B981"},
    6:  {"name": "Squamous Cell Carcinoma", "abbr": "scc",   "severity": "high",     "color": "#EF4444"},
    7:  {"name": "Tinea / Ringworm",        "abbr": "tin",   "severity": "moderate", "color": "#F59E0B"},
    8:  {"name": "Psoriasis",               "abbr": "pso",   "severity": "moderate", "color": "#F59E0B"},
    9:  {"name": "Healthy Skin",            "abbr": "hlt",   "severity": "none",     "color": "#6EE7B7"},
}

NUM_CLASSES = len(DISEASE_CLASSES)


class AttentionBlock(nn.Module):
    """Squeeze-and-Excitation style channel attention for feature refinement."""
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(x).view(x.size(0), x.size(1), 1, 1)
        return x * scale


class SkinDiseaseClassifier(nn.Module):
    """
    EfficientNetB3 backbone with:
      - Channel attention
      - Dropout regularization
      - Multi-layer classification head
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dropout_rate: float = 0.4,
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes

        # ── Backbone ──────────────────────────────────────────────────────────
        weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b3(weights=weights)

        # Remove the original classifier
        self.features = backbone.features        # Conv + MBConv blocks
        self.avgpool  = backbone.avgpool         # AdaptiveAvgPool2d(1)

        in_features = backbone.classifier[1].in_features  # 1536 for B3

        # ── Attention ─────────────────────────────────────────────────────────
        self.attention = AttentionBlock(in_features // 4)  # applied mid-feature

        # ── Classifier head ───────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

        # Initialize classifier weights
        self._init_weights()

    def _init_weights(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        logits = self.classifier(x)
        probs  = F.softmax(logits, dim=1)

        return {"logits": logits, "probabilities": probs}

    def predict(self, x: torch.Tensor) -> Dict:
        """Returns top-3 predictions with class info."""
        self.eval()
        with torch.no_grad():
            out   = self.forward(x)
            probs = out["probabilities"]

        top3_probs, top3_idx = torch.topk(probs, k=3, dim=1)

        results = []
        for prob, idx in zip(top3_probs[0].tolist(), top3_idx[0].tolist()):
            info = DISEASE_CLASSES[idx]
            results.append({
                "class_id":    idx,
                "disease":     info["name"],
                "abbreviation":info["abbr"],
                "confidence":  round(prob * 100, 2),
                "severity":    info["severity"],
                "color":       info["color"],
            })

        return {
            "top_prediction": results[0],
            "top3":           results,
            "raw_probs":      probs[0].tolist(),
        }


def build_model(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> SkinDiseaseClassifier:
    """
    Factory function. Loads pretrained ImageNet weights and optionally
    restores a fine-tuned checkpoint.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SkinDiseaseClassifier(num_classes=num_classes, pretrained=pretrained)

    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location=device)
        # Support both raw state-dicts and checkpoint dicts
        state_dict = state.get("model_state_dict", state)
        model.load_state_dict(state_dict)
        print(f"[✓] Loaded checkpoint: {checkpoint_path}")

    model = model.to(device)
    return model
