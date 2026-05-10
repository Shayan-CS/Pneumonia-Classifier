"""
Train ResNet18 for NORMAL vs PNEUMONIA chest X-ray classification.

Expected layout (under your data root, e.g. data/chest_xray):

    train/NORMAL, train/PNEUMONIA
    test/NORMAL, test/PNEUMONIA
    val/NORMAL, val/PNEUMONIA

Example (Kaggle Chest X-Ray Images): unzip into `data/chest_xray` so paths match above.

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --data-dir data/chest_xray --epochs 10 --output pneumonia_classifier.pth
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# Project root = parent of scripts/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class PneumoniaDataset(Dataset):
    def __init__(self, root_dir: str | Path, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.image_paths: list[Path] = []
        self.labels: list[int] = []

        for label_name, class_idx in [("NORMAL", 0), ("PNEUMONIA", 1)]:
            class_dir = self.root_dir / label_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing class folder: {class_dir}")
            for img_name in os.listdir(class_dir):
                path = class_dir / img_name
                if path.suffix.lower() in {".jpeg", ".jpg", ".png", ".bmp"}:
                    self.image_paths.append(path)
                    self.labels.append(class_idx)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pneumonia classifier (ResNet18)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "chest_xray",
        help="Folder containing train/, test/, val/",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "pneumonia_classifier.pth",
        help="Where to save state_dict",
    )
    args = parser.parse_args()

    data_root = args.data_dir
    train_dir = data_root / "train"
    test_dir = data_root / "test"
    val_dir = data_root / "val"
    for d in (train_dir, test_dir, val_dir):
        if not d.is_dir():
            raise SystemExit(f"Missing directory: {d}\nSee script docstring for expected layout.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_dataset = PneumoniaDataset(train_dir, transform=transform)
    test_dataset = PneumoniaDataset(test_dir, transform=transform)
    val_dataset = PneumoniaDataset(val_dir, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{args.epochs}], Loss: {running_loss / len(train_loader):.4f}")

        model.eval()
        val_labels: list[int] = []
        val_preds: list[int] = []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                _, preds = torch.max(model(images), 1)
                val_labels.extend(labels.cpu().numpy().tolist())
                val_preds.extend(preds.cpu().numpy().tolist())

        print(f"Validation Accuracy: {accuracy_score(val_labels, val_preds):.4f}")

    model.eval()
    test_labels: list[int] = []
    test_preds: list[int] = []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            _, preds = torch.max(model(images), 1)
            test_labels.extend(labels.cpu().numpy().tolist())
            test_preds.extend(preds.cpu().numpy().tolist())

    print(f"Test Accuracy: {accuracy_score(test_labels, test_preds):.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)
    print(f"Saved weights to {args.output}")


if __name__ == "__main__":
    main()
