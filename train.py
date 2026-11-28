"""Fine-tune a small CNN on your tomato images (run this in Google Colab with a GPU).

Expected folder layout (one sub-folder per grade):
    data/
      train/  ripe/  unripe/  damaged/  ...
      val/    ripe/  unripe/  damaged/  ...

Usage:
    python train.py --data data --epochs 10 --arch mobilenet_v3_small
The trained model is saved to model/tomato_grader.pt, which the API loads.
It also calibrates the "is this a tomato?" check (see app/ood_calibration.py).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from app.model import PREPROCESS


def make_model(arch: str, num_classes: int) -> torch.nn.Module:
    # Start from ImageNet weights (transfer learning), replace the last layer.
    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights="DEFAULT")
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, num_classes)
    elif arch == "resnet18":
        model = models.resnet18(weights="DEFAULT")
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(arch)
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--arch", default="mobilenet_v3_small", choices=["mobilenet_v3_small", "resnet18"])
    p.add_argument("--out", default="model/tomato_grader.pt")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}")

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(Path(args.data) / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(Path(args.data) / "val", transform=PREPROCESS)
    assert train_ds.classes == val_ds.classes, "train/ and val/ must have the same class folders"
    print("Classes:", train_ds.classes)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2)

    model = make_model(args.arch, len(train_ds.classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct = total = 0
        with torch.inference_mode():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item()
                total += y.numel()
        acc = correct / max(total, 1)
        print(f"epoch {epoch}: loss={loss.item():.4f} val_acc={acc:.3f}")

        if acc >= best_acc:  # keep the best model only
            best_acc = acc
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "arch": args.arch,
                "classes": train_ds.classes,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "val_accuracy": acc,
            }, args.out)
    print(f"Best val accuracy {best_acc:.3f}; saved to {args.out}")

    # Teach the app what a tomato photo looks like, so it can reject other images.
    from app.ood_calibration import calibrate
    summary = calibrate(args.out, Path(args.data) / "train", Path(args.data) / "val")
    print(f"Tomato check calibrated: threshold={summary['threshold']}, "
          f"{summary['val_rejected']} of {summary['val_images']} validation photos would be rejected")


if __name__ == "__main__":
    main()
