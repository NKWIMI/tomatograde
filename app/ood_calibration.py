"""Calibrate the "is this a tomato?" check and store it inside the model checkpoint.

The grader only knows its trained classes (e.g. fresh / rotten), so on its own it
must give one of them for ANY image, even a screenshot. This script teaches the app
what a normal tomato photo looks like to the network:

  1. Run the training photos through the model; keep the mean feature vector of each
     class and the covariance of the features (how much tomatoes vary, per direction).
  2. Score every validation photo with the Mahalanobis distance to the closest class
     mean (Lee et al., 2018). Unlike a simple distance, it notices images that differ
     in directions where real tomatoes hardly vary, such as logos and screenshots.
  3. Set the threshold so that `--keep` percent of the real tomato photos pass
     (default 99%). Images scoring above it are rejected as "not a tomato".

If you have a folder of non-tomato images (screenshots, other fruit, hands, tables...),
pass it with `--negatives` to see how many of them the threshold rejects.

Usage:
    python -m app.ood_calibration --train data/train --val data/val
    python -m app.ood_calibration --train data/train --val data/val --negatives data/not_tomato --keep 98
The checkpoint (default model/tomato_grader.pt) is updated in place; restart the app.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from app.model import PREPROCESS, TomatoGrader, tomato_score

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _images(folder: Path) -> list[Path]:
    return sorted(f for f in folder.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)


def extract_features(grader: TomatoGrader, files: list[Path], batch_size: int = 32) -> torch.Tensor:
    """Pooled backbone features for each image, shape (N, D)."""
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(files), batch_size):
            batch = torch.stack([PREPROCESS(Image.open(f).convert("RGB")) for f in files[i:i + batch_size]])
            chunks.append(grader.logits_and_features(batch)[1])
    return torch.cat(chunks) if chunks else torch.empty(0)


def fit_feature_stats(grader: TomatoGrader, train_dir: str | Path,
                      shrinkage: float = 0.01) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-class feature means (C, D) and the inverse shared covariance (D, D).

    A little shrinkage towards a diagonal matrix keeps the inverse stable when some
    feature directions barely vary in the training photos.
    """
    train_dir = Path(train_dir)
    means, centred = [], []
    for cls in grader.classes:
        files = _images(train_dir / cls)
        if not files:
            raise ValueError(f"No images found in {train_dir / cls} (one sub-folder per class: {grader.classes}).")
        feats = extract_features(grader, files).double()
        means.append(feats.mean(dim=0))
        centred.append(feats - means[-1])
    x = torch.cat(centred)
    cov = x.T @ x / len(x)
    cov = (1 - shrinkage) * cov + shrinkage * cov.diagonal().mean() * torch.eye(len(cov), dtype=cov.dtype)
    return torch.stack(means).float(), torch.linalg.inv(cov).float()


def choose_threshold(scores: torch.Tensor, keep_pct: float) -> float:
    """Smallest score that lets `keep_pct` percent of real tomato photos through."""
    if scores.numel() == 0:
        raise ValueError("No validation images to calibrate on.")
    return float(torch.quantile(scores.float(), keep_pct / 100.0))


def calibrate(model_path: str | Path, train_dir: str | Path, val_dir: str | Path,
              keep_pct: float = 99.0, negatives_dir: str | Path | None = None) -> dict:
    """Compute feature statistics + threshold, save them in the checkpoint, return a summary."""
    grader = TomatoGrader(model_path)
    means, precision = fit_feature_stats(grader, train_dir)
    val_scores = tomato_score(extract_features(grader, _images(Path(val_dir))), means, precision)
    threshold = choose_threshold(val_scores, keep_pct)

    summary = {"threshold": round(threshold, 2), "val_images": val_scores.numel(),
               "val_rejected": int((val_scores > threshold).sum())}
    if negatives_dir:
        neg_scores = tomato_score(extract_features(grader, _images(Path(negatives_dir))), means, precision)
        summary.update(negative_images=neg_scores.numel(), negatives_rejected=int((neg_scores > threshold).sum()))

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    ckpt["ood"] = {"method": "mahalanobis", "means": means, "precision": precision,
                   "threshold": threshold, "keep_pct": keep_pct}
    torch.save(ckpt, model_path)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True, help="training folder, one sub-folder per class")
    p.add_argument("--val", required=True, help="validation folder (real tomato photos)")
    p.add_argument("--model", default="model/tomato_grader.pt")
    p.add_argument("--keep", type=float, default=99.0, help="percent of real tomato photos that must pass")
    p.add_argument("--negatives", help="optional folder of non-tomato images, to measure the rejection rate")
    args = p.parse_args()

    s = calibrate(args.model, args.train, args.val, args.keep, args.negatives)
    print(f"Threshold: {s['threshold']}  (saved in {args.model})")
    print(f"Real tomato photos wrongly rejected: {s['val_rejected']} of {s['val_images']}")
    if "negative_images" in s:
        print(f"Non-tomato images rejected: {s['negatives_rejected']} of {s['negative_images']}")


if __name__ == "__main__":
    main()
