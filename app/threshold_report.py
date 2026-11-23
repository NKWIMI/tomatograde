"""Choose the review threshold from data instead of guessing.

Runs the model on a folder of labelled photos (one sub-folder per class, the same
layout as data/val) and shows, for each possible threshold:
  - how many photos would be flagged "Needs review" (work for a human),
  - how many mistakes would still pass without review (risk),
  - the accuracy of the photos that pass automatically.

Usage:
    python -m app.threshold_report --data data/val
    python -m app.threshold_report --data data/val --model model/tomato_grader.pt --csv report.csv
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]  # 0.50 ... 0.95


@dataclass
class Record:
    file: str
    true_label: str
    predicted: str
    confidence: float

    @property
    def correct(self) -> bool:
        return self.true_label == self.predicted


def threshold_table(records: list[Record], thresholds: list[float] = DEFAULT_THRESHOLDS) -> list[dict]:
    """For each threshold, count flagged photos and the mistakes that slip through.

    A photo is flagged when confidence < threshold, exactly like the API does.
    """
    if not records:
        raise ValueError("No records: the folder has no images.")
    total = len(records)
    rows = []
    for t in thresholds:
        flagged = [r for r in records if r.confidence < t]
        passed = [r for r in records if r.confidence >= t]
        missed = sum(not r.correct for r in passed)
        rows.append({
            "threshold": t,
            "flagged": len(flagged),
            "flagged_pct": round(100 * len(flagged) / total, 1),
            "missed_errors": missed,
            "auto_accuracy_pct": round(100 * (len(passed) - missed) / len(passed), 1) if passed else None,
        })
    return rows


def collect_records(grader, data_dir: str | Path) -> list[Record]:
    """Grade every image in data_dir/<class>/ and keep the true and predicted labels."""
    data_dir = Path(data_dir)
    class_dirs = sorted(d for d in data_dir.iterdir() if d.is_dir())
    if not class_dirs:
        raise ValueError(f"{data_dir} has no class sub-folders (expected e.g. {data_dir}/fresh, {data_dir}/rotten).")
    unknown = [d.name for d in class_dirs if d.name not in grader.classes]
    if unknown:
        raise ValueError(f"Folders {unknown} are not model classes {grader.classes}.")
    records = []
    for d in class_dirs:
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMAGE_SUFFIXES:
                out = grader.predict(f.read_bytes())
                records.append(Record(str(f), d.name, out["prediction"], out["confidence"]))
    return records


def format_table(rows: list[dict], total: int, total_errors: int) -> str:
    lines = [f"{total} photos, {total_errors} wrong predictions in total.",
             "",
             "threshold | flagged for review | mistakes not flagged | accuracy of auto-accepted",
             "----------|--------------------|----------------------|--------------------------"]
    for r in rows:
        acc = "-" if r["auto_accuracy_pct"] is None else f"{r['auto_accuracy_pct']}%"
        lines.append(f"{r['threshold']:>9.2f} | {r['flagged']:>5} ({r['flagged_pct']:>5}%)    "
                     f"| {r['missed_errors']:>20} | {acc:>24}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder with one sub-folder per class")
    p.add_argument("--model", default="model/tomato_grader.pt")
    p.add_argument("--csv", help="also save every prediction to this CSV file")
    args = p.parse_args()

    from app.model import TomatoGrader  # imported here so the table code has no torch dependency

    records = collect_records(TomatoGrader(args.model), args.data)
    rows = threshold_table(records)
    print(format_table(rows, len(records), sum(not r.correct for r in records)))
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "true_label", "predicted", "confidence", "correct"])
            for r in records:
                w.writerow([r.file, r.true_label, r.predicted, r.confidence, r.correct])
        print(f"\nSaved {len(records)} predictions to {args.csv}")


if __name__ == "__main__":
    main()
