"""API tests. They create a tiny untrained model and a temporary database,
so they run without your real model file."""
import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.model import TomatoGrader, build_model

CLASSES = ["damaged", "ripe", "unripe"]


def make_checkpoint(path, arch="mobilenet_v3_small"):
    model = build_model(arch, len(CLASSES))
    torch.save({"arch": arch, "classes": CLASSES, "state_dict": model.state_dict(), "val_accuracy": 0.9}, path)
    return path


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    import app.main as main
    main.MODEL_PATH = str(make_checkpoint(tmp / "test.pt"))
    main.TOMATO_GATE = False  # the ImageNet gate is tested in test_tomato_check.py
    main.DB_PATH = str(tmp / "history.db")
    main.IMAGE_DIR = str(tmp / "images")
    with TestClient(main.app) as c:
        yield c


def jpeg_bytes(color=(200, 40, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (300, 300), color).save(buf, format="JPEG")
    return buf.getvalue()


def upload(name="tomato.jpg", data=None, mime="image/jpeg"):
    return (name, data if data is not None else jpeg_bytes(), mime)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


@pytest.mark.parametrize("path", ["/", "/history", "/review", "/dashboard", "/about"])
def test_pages_load(client, path):
    r = client.get(path)
    assert r.status_code == 200 and "TomatoGrade" in r.text


def test_model_info(client):
    body = client.get("/api/model").json()
    assert body["classes"] == CLASSES and body["num_parameters"] > 0 and body["val_accuracy"] == 0.9


def test_predict_saves_to_history(client):
    r = client.post("/api/predict", files={"file": upload()})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in CLASSES and 0 <= body["confidence"] <= 1
    assert "heatmap" not in body
    # untrained model is unsure -> flagged for human review
    assert body["needs_review"] is True
    items = client.get("/api/history").json()["items"]
    assert items[0]["id"] == body["id"] and items[0]["thumbnail"].startswith("data:image/jpeg")


def test_predict_with_explanation(client):
    r = client.post("/api/predict", files={"file": upload()}, data={"explain": "true"})
    assert r.status_code == 200 and r.json()["heatmap"].startswith("data:image/png;base64,")
    measures = r.json()["photo_check"]["measures"]
    assert 0 <= measures["attention_on_tomato"] <= 1  # Grad-CAM features need the heatmap


def test_predict_names_photo_problems(client):
    dark = upload(data=jpeg_bytes((25, 8, 6)))
    check = client.post("/api/predict", files={"file": dark}).json()["photo_check"]
    assert "too_dark" in [i["code"] for i in check["issues"]]
    assert "attention_on_tomato" not in check["measures"]  # no heatmap asked for


def test_batch_reports_bad_files_without_failing(client):
    files = [("files", upload("a.jpg")), ("files", upload("b.jpg", jpeg_bytes((60, 160, 40)))),
             ("files", upload("bad.txt", b"hello", "text/plain"))]
    body = client.post("/api/predict/batch", files=files).json()
    assert len(body["results"]) == 2
    assert body["errors"][0]["filename"] == "bad.txt"


def test_history_filters_and_stats(client):
    stats = client.get("/api/stats").json()
    assert stats["total"] >= 4
    assert sum(x["count"] for x in stats["by_label"]) == stats["total"]
    assert len(stats["per_day"]) == 14 and stats["per_day"][-1]["count"] >= 4
    label = stats["by_label"][0]["label"]
    filtered = client.get("/api/history", params={"label": label}).json()
    assert all(i["label"] == label for i in filtered["items"])
    assert client.get("/api/history", params={"review_only": True}).json()["total"] == stats["needs_review"]


def test_export_csv(client):
    r = client.get("/api/history/export.csv")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert r.text.splitlines()[0].startswith("id,created_at_utc,filename,grade")


def test_rejects_bad_inputs(client):
    assert client.post("/api/predict", files={"file": upload("n.txt", b"x", "text/plain")}).status_code == 415
    assert client.post("/api/predict", files={"file": upload("bad.jpg", b"not a jpeg")}).status_code == 400


def test_clear_history(client):
    assert client.delete("/api/history").json()["deleted"] >= 1
    assert client.get("/api/stats").json()["total"] == 0


def test_gradcam_works_for_resnet18(tmp_path):
    grader = TomatoGrader(make_checkpoint(tmp_path / "r.pt", arch="resnet18"))
    assert grader.predict(jpeg_bytes(), explain=True)["heatmap"].startswith("data:image/png")
