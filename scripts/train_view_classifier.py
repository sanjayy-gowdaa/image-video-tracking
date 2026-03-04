"""
train_view_classifier.py
------------------------
Fine-tune EfficientNet-B0 (pretrained on ImageNet) to classify images
as "aerial" (0) or "ground" (1).

Dataset layout expected:
    view_classifier_data/
        aerial/   ← DOTA tiles (class 0)
        ground/   ← low-altitude military images (class 1)

Output:
    view_classifier_cnn.pt   ← TorchScript model (~22 MB, ready for inference)
    view_clf_label_map.json  ← {0: "aerial", 1: "ground"}

Usage:
    python train_view_classifier.py
    python train_view_classifier.py --epochs 20 --batch 32
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

# ──────────────────────────── config ─────────────────────────────────────────

BASE        = Path(__file__).parent
DATA_DIR    = BASE / "view_classifier_data"
OUT_MODEL   = BASE / "view_classifier_cnn.pt"
OUT_LABELS  = BASE / "view_clf_label_map.json"

CLASSES     = {0: "aerial", 1: "ground"}
IMG_SIZE    = 224
VAL_SPLIT   = 0.20       # 20% held out for validation
SEED        = 42

# ──────────────────────────── CLI args ───────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",   type=int,   default=15)
    p.add_argument("--batch",    type=int,   default=32)
    p.add_argument("--lr",       type=float, default=1e-3)
    p.add_argument("--workers",  type=int,   default=2)
    p.add_argument("--data_dir", type=str,   default=str(DATA_DIR))
    p.add_argument("--out",      type=str,   default=str(OUT_MODEL))
    p.add_argument("--freeze",   action="store_true",
                   help="Freeze backbone, train only the head (faster but less accurate)")
    return p.parse_args()


# ──────────────────────────── transforms ─────────────────────────────────────

def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])


# ──────────────────────────── dataset ────────────────────────────────────────

def load_datasets(data_dir: str, batch: int, workers: int):
    data_path = Path(data_dir)

    # Verify folders exist
    classes_found = [d.name for d in data_path.iterdir() if d.is_dir()]
    print(f"Classes found in {data_path}: {sorted(classes_found)}")

    # Full dataset (no transform yet — we'll apply per-split)
    full_ds = datasets.ImageFolder(data_path)
    print(f"Total images : {len(full_ds)}")
    print(f"Class → idx  : {full_ds.class_to_idx}")   # e.g. {'aerial':0,'ground':1}

    # Split
    n_val   = int(len(full_ds) * VAL_SPLIT)
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )

    # Apply transforms — wrap splits with transform-aware dataset
    train_ds.dataset = _TransformedSubset(train_ds.dataset, get_transforms(True))
    val_ds.dataset   = _TransformedSubset(val_ds.dataset,   get_transforms(False))

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True,
                              num_workers=workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch, shuffle=False,
                              num_workers=workers, pin_memory=True)

    print(f"Train: {n_train}  Val: {n_val}")
    return train_loader, val_loader, full_ds.class_to_idx


class _TransformedSubset(datasets.ImageFolder):
    """Thin wrapper to override the transform on a shared ImageFolder."""
    def __init__(self, base: datasets.ImageFolder, transform):
        # Copy attributes without re-scanning disk
        self.__dict__.update(base.__dict__)
        self.transform = transform


# ──────────────────────────── model ──────────────────────────────────────────

def build_model(freeze_backbone: bool = False) -> nn.Module:
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False

    # Replace classifier head: 1280 → 2
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 2),
    )
    return model


# ──────────────────────────── training loop ──────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = correct = total = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds       = out.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out  = model(imgs)
        loss = criterion(out, labels)

        total_loss += loss.item() * imgs.size(0)
        preds       = out.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, 100.0 * correct / total


# ──────────────────────────── main ───────────────────────────────────────────

def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice : {device}")
    if device.type == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")

    # Data
    train_loader, val_loader, class_to_idx = load_datasets(
        args.data_dir, args.batch, args.workers
    )

    # Model
    model = build_model(freeze_backbone=args.freeze).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable:,}")

    # Loss + optimiser + scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    # Training
    best_val_acc = 0.0
    print(f"\n{'Epoch':<7} {'Train Loss':<13} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<10} {'LR'}")
    print("─" * 72)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        lr  = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0
        print(f"{epoch:<7} {tr_loss:<13.4f} {tr_acc:<12.2f} {va_loss:<12.4f} {va_acc:<10.2f} {lr:.2e}  ({elapsed:.1f}s)")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            # Save TorchScript model (no class definition needed for inference)
            scripted = torch.jit.script(model)
            scripted.save(str(args.out))
            print(f"  ✓ Saved best model  (val_acc={va_acc:.2f}%)")

    print(f"\nBest val accuracy : {best_val_acc:.2f}%")
    print(f"Model saved       : {args.out}")

    # Save label map (always maps to aerial/ground regardless of folder sort order)
    idx_to_class = {str(v): k for k, v in class_to_idx.items()}
    with open(OUT_LABELS, "w") as f:
        json.dump(idx_to_class, f, indent=2)
    print(f"Label map saved   : {OUT_LABELS}")


if __name__ == "__main__":
    main()
