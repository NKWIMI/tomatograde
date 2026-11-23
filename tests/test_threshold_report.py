"""Tests for the threshold report (app/threshold_report.py)."""
import pytest
import torch
from PIL import Image

from app.model import TomatoGrader, build_model
from app.threshold_report import Record, collect_records, format_table, threshold_table


def rec(true, pred, conf):
    return Record(file="x.jpg", true_label=true, predicted=pred, confidence=conf)


# The two failure cases from the demo were wrong at 76% confidence.
RECORDS = [
    rec("fresh", "fresh", 0.99),
    rec("rotten", "rotten", 0.95),
    rec("fresh", "fresh", 0.55),
    rec("rotten", "fresh", 0.765),  # mould photo graded Fresh
    rec("rotten", "fresh", 0.58),
]


def row(rows, t):
    return next(r for r in rows if r["threshold"] == t)


def test_default_threshold_lets_the_76_percent_mistake_through():
    r = row(threshold_table(RECORDS), 0.6)
    assert r["flagged"] == 2           # 0.55 and 0.58
    assert r["missed_errors"] == 1     # the 0.765 mould photo is not flagged


def test_higher_threshold_catches_it_but_flags_more_photos():
    r = row(threshold_table(RECORDS), 0.8)
    assert r["missed_errors"] == 0
    assert r["flagged"] == 3
    assert r["flagged_pct"] == 60.0
    assert r["auto_accuracy_pct"] == 100.0


def test_flagged_count_never_decreases_when_threshold_rises():
    flagged = [r["flagged"] for r in threshold_table(RECORDS)]
    assert flagged == sorted(flagged)


def test_threshold_above_every_confidence_flags_everything():
    r = threshold_table(RECORDS, [1.0])[0]
    assert r["flagged"] == len(RECORDS)
    assert r["auto_accuracy_pct"] is None


def test_empty_folder_is_an_error():
    with pytest.raises(ValueError):
        threshold_table([])


def test_format_table_shows_totals():
    text = format_table(threshold_table(RECORDS), len(RECORDS), 2)
    assert text.startswith("5 photos, 2 wrong predictions")
    assert "0.60" in text


def test_collect_records_reads_class_folders(tmp_path):
    classes = ["fresh", "rotten"]
    ckpt = tmp_path / "m.pt"
    torch.save({"arch": "mobilenet_v3_small", "classes": classes,
                "state_dict": build_model("mobilenet_v3_small", 2).state_dict()}, ckpt)
    for name, color in [("fresh", (200, 40, 30)), ("rotten", (90, 80, 60))]:
        (tmp_path / "val" / name).mkdir(parents=True)
        Image.new("RGB", (64, 64), color).save(tmp_path / "val" / name / "a.jpg")
    (tmp_path / "val" / "fresh" / "notes.txt").write_text("ignored")

    records = collect_records(TomatoGrader(ckpt), tmp_path / "val")
    assert sorted(r.true_label for r in records) == classes
    assert all(r.predicted in classes and 0 <= r.confidence <= 1 for r in records)


def test_collect_records_rejects_unknown_class_folder(tmp_path):
    ckpt = tmp_path / "m.pt"
    torch.save({"arch": "mobilenet_v3_small", "classes": ["fresh", "rotten"],
                "state_dict": build_model("mobilenet_v3_small", 2).state_dict()}, ckpt)
    (tmp_path / "val" / "banana").mkdir(parents=True)
    with pytest.raises(ValueError, match="banana"):
        collect_records(TomatoGrader(ckpt), tmp_path / "val")
