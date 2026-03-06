#!/usr/bin/env python3
"""
Train a MobileNetV3-Small classifier for raw_code identification.

Classifies 128x128 RGB crops around YOLO detections into one of N classes
(letter codes like S, VU, HT, DM, etc.) plus a "none" class.

Uses heavy augmentation and class-weighted loss to handle imbalanced data.

Usage:
    python train_code_classifier.py \
        --dataset-dir path/to/classifier_dataset \
        --output-dir path/to/output \
        --epochs 100 \
        --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    """Get the best available device (MPS for Apple Silicon, CUDA, or CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(num_classes: int) -> nn.Module:
    """Build a MobileNetV3-Small model for classification."""
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

    # Replace classifier head
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.Hardswish(),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes),
    )

    return model


def get_transforms(crop_size: int = 128) -> tuple:
    """Get training and validation transforms."""
    train_transform = transforms.Compose([
        transforms.Resize((crop_size, crop_size)),
        transforms.RandomAffine(
            degrees=15,
            translate=(0.15, 0.15),
            scale=(0.8, 1.2),
            shear=10,
        ),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.3,
            hue=0.05,
        ),
        transforms.RandomGrayscale(p=0.1),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((crop_size, crop_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    return train_transform, val_transform


def compute_class_weights(dataset: datasets.ImageFolder, device: torch.device) -> torch.Tensor:
    """Compute inverse frequency class weights for imbalanced data."""
    class_counts = [0] * len(dataset.classes)
    for _, label in dataset.samples:
        class_counts[label] += 1

    total = sum(class_counts)
    weights = []
    for count in class_counts:
        if count == 0:
            weights.append(1.0)
        else:
            weights.append(total / (len(class_counts) * count))

    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Train for one epoch. Returns (loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate model. Returns (loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train raw_code classifier")
    parser.add_argument(
        "--dataset-dir", type=Path, required=True,
        help="Dataset directory with train/ and val/ subdirectories"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Output directory for model weights (default: dataset-dir/model)"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    args = parser.parse_args()

    output_dir = args.output_dir or args.dataset_dir / "model"
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    logger.info("Using device: %s", device)

    # Load datasets
    train_transform, val_transform = get_transforms(args.crop_size)

    train_dir = args.dataset_dir / "train"
    val_dir = args.dataset_dir / "val"

    if not train_dir.exists():
        logger.error("Training directory not found: %s", train_dir)
        return

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    logger.info("Training samples: %d, classes: %d", len(train_dataset), len(train_dataset.classes))
    logger.info("Classes: %s", train_dataset.classes)

    # Check if val set has all required classes (rare classes with 1 sample
    # will have empty val dirs, so fall back to random split)
    val_has_samples = val_dir.exists() and any(
        any(d.iterdir()) for d in val_dir.iterdir() if d.is_dir()
    )
    val_classes_ok = True
    if val_has_samples:
        for cls_dir in val_dir.iterdir():
            if cls_dir.is_dir() and not any(cls_dir.iterdir()):
                val_classes_ok = False
                break

    if val_has_samples and val_classes_ok:
        val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
        logger.info("Validation samples: %d", len(val_dataset))
    else:
        # Merge train+val into one dataset, then random split
        # This handles rare classes that only have 1 sample
        logger.info("Val set incomplete, using random split from train data")
        full_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
        val_size = max(1, int(len(full_dataset) * 0.15))
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        logger.info("Split: %d train, %d val", train_size, val_size)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    # Build model
    num_classes = len(train_dataset.classes) if hasattr(train_dataset, 'classes') else len(train_dataset.dataset.classes)
    model = build_model(num_classes).to(device)
    logger.info("Model: MobileNetV3-Small, %d classes", num_classes)

    # Compute class weights for imbalanced data
    base_dataset = train_dataset if hasattr(train_dataset, 'classes') else train_dataset.dataset
    class_weights = compute_class_weights(base_dataset, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        logger.info(
            "Epoch %d/%d — train_loss=%.4f train_acc=%.3f val_loss=%.4f val_acc=%.3f",
            epoch, args.epochs, train_loss, train_acc, val_loss, val_acc,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0

            # Save best model
            save_path = output_dir / "code_classifier_best.pt"
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_labels": base_dataset.classes,
                "num_classes": num_classes,
                "crop_size": args.crop_size,
                "val_acc": val_acc,
                "epoch": epoch,
            }, save_path)
            logger.info("Saved best model (val_acc=%.3f) to %s", val_acc, save_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info("Early stopping at epoch %d (best val_acc=%.3f)", epoch, best_val_acc)
                break

    # Save final model
    final_path = output_dir / "code_classifier_final.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_labels": base_dataset.classes,
        "num_classes": num_classes,
        "crop_size": args.crop_size,
        "val_acc": val_acc,
        "epoch": epoch,
    }, final_path)
    logger.info("Saved final model to %s", final_path)

    # Save class labels separately for easy loading
    labels_path = output_dir / "class_labels.json"
    with open(labels_path, "w") as f:
        json.dump(base_dataset.classes, f, indent=2)

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.3f}")
    print(f"Model saved to: {output_dir}")


if __name__ == "__main__":
    main()
