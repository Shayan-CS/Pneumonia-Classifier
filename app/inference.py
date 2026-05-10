"""PyTorch ResNet18 inference for chest X-ray binary classification."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# Project root (parent of `app/`)
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "pneumonia_classifier.pth"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASS_NAMES = ("NORMAL", "PNEUMONIA")


def build_model(num_classes: int = 2) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@dataclass
class Prediction:
    label: str
    confidence: float  # 0–100
    scores: dict[str, float]  # class name -> probability 0–1


class PneumoniaModel:
    def __init__(self, model_path: str | Path | None = None, device: torch.device | None = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.model = build_model()
        self.model_loaded = path.is_file()
        if self.model_loaded:
            try:
                state = torch.load(path, map_location=self.device, weights_only=True)
            except TypeError:  # PyTorch < 2.4
                state = torch.load(path, map_location=self.device)
            self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def predict_bytes(self, image_bytes: bytes) -> Prediction:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().tolist()

        idx = int(torch.argmax(torch.tensor(probs)).item())
        label = CLASS_NAMES[idx]
        confidence = probs[idx] * 100.0

        scores = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
        return Prediction(label=label, confidence=confidence, scores=scores)


def is_allowed_image_content_type(content_type: str | None) -> bool:
    if not content_type:
        return False
    ct = content_type.split(";")[0].strip().lower()
    return ct.startswith("image/")
