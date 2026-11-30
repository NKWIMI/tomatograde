"""Tests for the two image checks:
  - the "is this a tomato?" gate (TomatoGate), which rejects the upload, and
  - the "unusual photo" check (app/ood_calibration.py), which only asks for a human review.

The real gate downloads ImageNet weights, so a small fake classifier stands in for it here:
it calls reddish images "produce" and everything else not. Plain red/brown images stand in
for tomato photos and random noise for a non-tomato image such as a screenshot."""
import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.model import PRODUCE_CLASSES, TomatoGate, TomatoGrader, build_model
from app.ood_calibration import calibrate, choose_threshold

CLASSES = ["fresh", "rotten"]
TOMATO_COLORS = {"fresh": [(200, 40, 30), (210, 50, 35), (190, 35, 25)],
                 "rotten": [(110, 60, 30), (100, 55, 25), (120, 65, 35)]}


class FakeImageNet(torch.nn.Module):
    """1000 ImageNet logits: a produce class wins when the image is clearly red."""

    def forward(self, x):
        logits = torch.zeros(x.shape[0], 1000)
        redness = x[:, 0].mean(dim=(1, 2)) - x[:, 2].mean(dim=(1, 2))
        logits[:, PRODUCE_CLASSES[0]] = torch.where(redness > 0.5, 20.0, -20.0)
        return logits


def fake_gate(threshold=0.05):
    return TomatoGate(threshold=threshold, model=FakeImageNet())


def make_checkpoint(path):
    torch.manual_seed(0)
    model = build_model("mobilenet_v3_small", len(CLASSES))
    torch.save({"arch": "mobilenet_v3_small", "classes": CLASSES, "state_dict": model.state_dict()}, path)
    return path


def solid(color) -> Image.Image:
    return Image.new("RGB", (300, 300), color)


def noise() -> Image.Image:
    return Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8))


def as_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_dataset(root):
    for split in ("train", "val"):
        for cls, colors in TOMATO_COLORS.items():
            (root / split / cls).mkdir(parents=True)
            for i, c in enumerate(colors):
                solid(c).save(root / split / cls / f"{i}.png")
    (root / "not_tomato").mkdir()
    noise().save(root / "not_tomato" / "noise.png")
    return root


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ood")
    data = make_dataset(tmp / "data")
    ckpt = make_checkpoint(tmp / "model.pt")
    summary = calibrate(ckpt, data / "train", data / "val", keep_pct=100, negatives_dir=data / "not_tomato")
    return ckpt, summary


# ---------- "unusual photo" calibration ----------
def test_choose_threshold_keeps_requested_share():
    scores = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    assert choose_threshold(scores, 100) == pytest.approx(0.5)
    assert choose_threshold(scores, 50) == pytest.approx(0.3)


def test_calibration_flags_noise_but_keeps_tomatoes(calibrated):
    _, s = calibrated
    assert s["val_rejected"] == 0 and s["val_images"] == 6
    assert s["negatives_rejected"] == 1


def test_grader_marks_unusual_photo(calibrated):
    grader = TomatoGrader(calibrated[0])
    assert grader.unusual_check_enabled and not grader.tomato_check_enabled
    assert grader.predict(as_bytes(solid((200, 40, 30))))["unusual"] is False
    out = grader.predict(as_bytes(noise()))
    assert out["unusual"] is True and out["is_tomato"] is None


def test_uncalibrated_model_skips_the_unusual_check(tmp_path):
    grader = TomatoGrader(make_checkpoint(tmp_path / "plain.pt"))
    assert not grader.unusual_check_enabled
    assert grader.predict(as_bytes(noise()))["unusual"] is None


# ---------- "is this a tomato?" gate ----------
def test_gate_rejects_non_tomato_and_skips_heatmap(calibrated):
    grader = TomatoGrader(calibrated[0], gate=fake_gate())
    tomato = grader.predict(as_bytes(solid((200, 40, 30))), explain=True)
    assert tomato["is_tomato"] is True and tomato["produce_prob"] > 0.9 and "heatmap" in tomato
    other = grader.predict(as_bytes(noise()), explain=True)
    assert other["is_tomato"] is False and "heatmap" not in other


@pytest.fixture
def api(calibrated, tmp_path, monkeypatch):
    import app.main as main
    monkeypatch.setattr(main, "MODEL_PATH", str(calibrated[0]))
    monkeypatch.setattr(main, "DB_PATH", str(tmp_path / "history.db"))
    monkeypatch.setattr(main, "IMAGE_DIR", str(tmp_path / "images"))
    monkeypatch.setattr(main, "TOMATO_GATE", True)
    monkeypatch.setattr(main, "TomatoGate", lambda threshold: fake_gate(threshold))
    with TestClient(main.app) as c:
        yield c, main


TOMATO = ("t.png", as_bytes(solid((200, 40, 30))), "image/png")
SCREENSHOT = ("screenshot.png", as_bytes(noise()), "image/png")


def test_api_rejects_non_tomato_and_does_not_save_it(api):
    c, _ = api
    health = c.get("/health").json()
    assert health["tomato_check"] is True and health["unusual_check"] is True

    ok = c.post("/api/predict", files={"file": TOMATO}).json()
    assert ok["is_tomato"] is True and "unusual_photo" not in ok["review_reasons"]
    r = c.post("/api/predict", files={"file": SCREENSHOT})
    assert r.status_code == 422 and "does not look like a tomato" in r.json()["detail"]

    batch = c.post("/api/predict/batch", files=[("files", TOMATO), ("files", SCREENSHOT)]).json()
    assert len(batch["results"]) == 1 and batch["errors"][0]["filename"] == "screenshot.png"
    assert c.get("/api/history").json()["total"] == 2  # only the two tomato photos


def test_api_sends_unusual_photo_to_review(api, monkeypatch):
    c, main = api
    monkeypatch.setattr(main, "UNUSUAL_THRESHOLD", -1.0)  # every photo counts as unusual
    body = c.post("/api/predict", files={"file": TOMATO}).json()
    assert body["needs_review"] is True and "unusual_photo" in body["review_reasons"]
