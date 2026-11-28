"""Tests for the "is this a tomato?" check (app/ood_calibration.py and its use in the API).

A tiny untrained model is used; plain red/brown images stand in for tomato photos and
random noise stands in for a non-tomato image such as a screenshot."""
import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.model import TomatoGrader, build_model
from app.ood_calibration import calibrate, choose_threshold

CLASSES = ["fresh", "rotten"]
TOMATO_COLORS = {"fresh": [(200, 40, 30), (210, 50, 35), (190, 35, 25)],
                 "rotten": [(110, 60, 30), (100, 55, 25), (120, 65, 35)]}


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


def test_choose_threshold_keeps_requested_share():
    scores = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    assert choose_threshold(scores, 100) == pytest.approx(0.5)
    assert choose_threshold(scores, 50) == pytest.approx(0.3)


def test_calibration_rejects_noise_but_keeps_tomatoes(calibrated):
    _, s = calibrated
    assert s["val_rejected"] == 0 and s["val_images"] == 6
    assert s["negatives_rejected"] == 1


def test_grader_flags_non_tomato(calibrated):
    grader = TomatoGrader(calibrated[0])
    assert grader.tomato_check_enabled
    assert grader.predict(as_bytes(solid((200, 40, 30))))["is_tomato"] is True
    out = grader.predict(as_bytes(noise()), explain=True)
    assert out["is_tomato"] is False and "heatmap" not in out


def test_uncalibrated_model_skips_the_check(tmp_path):
    grader = TomatoGrader(make_checkpoint(tmp_path / "plain.pt"))
    assert not grader.tomato_check_enabled
    assert grader.predict(as_bytes(noise()))["is_tomato"] is None


def test_api_rejects_non_tomato_and_does_not_save_it(calibrated, tmp_path):
    import app.main as main
    main.MODEL_PATH, main.DB_PATH = str(calibrated[0]), str(tmp_path / "history.db")
    with TestClient(main.app) as c:
        assert c.get("/health").json()["tomato_check"] is True
        tomato = ("t.png", as_bytes(solid((200, 40, 30))), "image/png")
        screenshot = ("screenshot.png", as_bytes(noise()), "image/png")

        assert c.post("/api/predict", files={"file": tomato}).status_code == 200
        r = c.post("/api/predict", files={"file": screenshot})
        assert r.status_code == 422 and "does not look like a tomato" in r.json()["detail"]

        batch = c.post("/api/predict/batch", files=[("files", tomato), ("files", screenshot)]).json()
        assert len(batch["results"]) == 1 and batch["errors"][0]["filename"] == "screenshot.png"

        assert c.get("/api/history").json()["total"] == 2  # only the two tomato photos
