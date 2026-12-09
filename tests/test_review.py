"""Tests for the human review loop: review a grade, measure the model against people,
and export the reviewed photos as a training dataset."""
import csv
import io
import sqlite3
import zipfile

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.db import HistoryStore
from app.model import build_model

CLASSES = ["fresh", "rotten"]


def jpeg(color=(200, 40, 30), size=(800, 600)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    import app.main as main
    ckpt = tmp_path / "model.pt"
    torch.save({"arch": "mobilenet_v3_small", "classes": CLASSES,
                "state_dict": build_model("mobilenet_v3_small", 2).state_dict()}, ckpt)
    monkeypatch.setattr(main, "MODEL_PATH", str(ckpt))
    monkeypatch.setattr(main, "DB_PATH", str(tmp_path / "history.db"))
    monkeypatch.setattr(main, "IMAGE_DIR", str(tmp_path / "images"))
    monkeypatch.setattr(main, "TOMATO_GATE", False)
    with TestClient(main.app) as c:
        yield c


def grade(c, name="t.jpg", color=(200, 40, 30)) -> dict:
    r = c.post("/api/predict", files={"file": (name, jpeg(color), "image/jpeg")})
    assert r.status_code == 200
    return r.json()


def test_review_queue_and_undo(client):
    first = grade(client)
    assert first["needs_review"]  # untrained model: low confidence, so it waits for a person
    pending = client.get("/api/history", params={"status": "pending"}).json()
    assert [i["id"] for i in pending["items"]] == [first["id"]]

    other = next(c for c in CLASSES if c != first["prediction"])
    body = client.post(f"/api/history/{first['id']}/review", json={"label": other}).json()
    assert body["human_label"] == other and body["reviewed_at"]
    assert client.get("/api/history", params={"status": "pending"}).json()["total"] == 0
    assert client.get("/api/history", params={"status": "reviewed"}).json()["total"] == 1

    undone = client.post(f"/api/history/{first['id']}/review", json={"label": None}).json()
    assert undone["human_label"] is None
    assert client.get("/api/history", params={"status": "pending"}).json()["total"] == 1


def test_review_rejects_bad_label_and_unknown_id(client):
    rec = grade(client)
    assert client.post(f"/api/history/{rec['id']}/review", json={"label": "purple"}).status_code == 422
    assert client.post("/api/history/9999/review", json={"label": "fresh"}).status_code == 404
    assert client.post(f"/api/history/{rec['id']}/review", json={"label": "not_tomato"}).status_code == 200


def test_saved_photo_is_small_jpeg(client):
    rec = grade(client)
    r = client.get(f"/api/history/{rec['id']}/image")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert min(Image.open(io.BytesIO(r.content)).size) == 320  # 800x600 upload, shrunk to a 320 px short side
    assert client.get("/api/history/9999/image").status_code == 404


def test_stats_compare_model_with_reviewers(client):
    a, b, c = grade(client, "a.jpg"), grade(client, "b.jpg"), grade(client, "c.jpg")
    wrong = next(x for x in CLASSES if x != b["prediction"])
    client.post(f"/api/history/{a['id']}/review", json={"label": a["prediction"]})  # model was right
    client.post(f"/api/history/{b['id']}/review", json={"label": wrong})            # model was wrong
    r = client.get("/api/stats").json()["review"]
    assert r["reviewed"] == 2 and r["pending"] == 1 and r["agreement"] == 0.5
    assert r["flagged"] == {"reviewed": 2, "agreement": 0.5}
    assert r["confident"] == {"reviewed": 0, "agreement": None}
    assert sum(x["count"] for x in r["confusion"]) == 2
    assert {"model": b["prediction"], "human": wrong, "count": 1} in r["confusion"]


def test_export_is_a_training_folder_layout(client):
    a, b = grade(client, "a.jpg"), grade(client, "b.jpg")
    grade(client, "not_reviewed.jpg")
    client.post(f"/api/history/{a['id']}/review", json={"label": "rotten"})
    client.post(f"/api/history/{b['id']}/review", json={"label": "not_tomato"})

    r = client.get("/api/review/export.zip")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert sorted(z.namelist()) == sorted([f"rotten/{a['id']}.jpg", f"not_tomato/{b['id']}.jpg", "labels.csv"])
    rows = list(csv.DictReader(io.StringIO(z.read("labels.csv").decode())))
    assert [row["human_label"] for row in rows] == ["rotten", "not_tomato"]
    assert rows[0]["original_filename"] == "a.jpg" and rows[0]["model_grade"] == a["prediction"]


def test_history_csv_has_human_label(client):
    rec = grade(client)
    client.post(f"/api/history/{rec['id']}/review", json={"label": "fresh"})
    lines = client.get("/api/history/export.csv").text.splitlines()
    assert lines[0].endswith("review_reasons,human_label,reviewed_at_utc")
    assert ",fresh," in lines[1]


def test_clear_history_deletes_saved_photos(client, tmp_path):
    grade(client)
    assert list((tmp_path / "images").glob("*.jpg"))
    client.delete("/api/history")
    assert not list((tmp_path / "images").glob("*.jpg"))


def test_old_database_is_upgraded(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,"
                " filename TEXT, label TEXT NOT NULL, confidence REAL NOT NULL, top_k TEXT NOT NULL,"
                " latency_ms REAL NOT NULL, needs_review INTEGER NOT NULL, thumbnail TEXT)")
    con.execute("INSERT INTO predictions (created_at, filename, label, confidence, top_k, latency_ms, needs_review)"
                " VALUES ('2026-11-01T00:00:00+00:00', 'old.jpg', 'fresh', 0.7, '[]', 10, 1)")
    con.commit()
    con.close()

    store = HistoryStore(db)
    old = store.list(status="pending")["items"][0]
    assert old["filename"] == "old.jpg" and old["human_label"] is None and old["review_reasons"] == []
    assert store.set_review(old["id"], "rotten")["human_label"] == "rotten"


def test_csv_exports_neutralise_formulas_in_file_names(client):
    grade(client, name="=HYPERLINK(\"http://evil.example\",\"x\").jpg")
    rows = list(csv.reader(io.StringIO(client.get("/api/history/export.csv").text)))
    assert rows[1][2].startswith("'=HYPERLINK")
    rid = int(rows[1][0])
    client.post(f"/api/history/{rid}/review", json={"label": "rotten"})
    z = zipfile.ZipFile(io.BytesIO(client.get("/api/review/export.zip").content))
    labels = list(csv.reader(io.StringIO(z.read("labels.csv").decode())))
    assert labels[1][2].startswith("'=HYPERLINK")


def test_rejects_truncated_and_oversized_images(client, monkeypatch):
    import app.main as main
    r = client.post("/api/predict", files={"file": ("cut.jpg", jpeg()[:400], "image/jpeg")})
    assert r.status_code == 400
    monkeypatch.setattr(main, "MAX_PIXELS", 100_000)   # 800x600 = 480,000 pixels
    r = client.post("/api/predict", files={"file": ("big.jpg", jpeg(), "image/jpeg")})
    assert r.status_code == 413 and "800x600" in r.json()["detail"]
    assert client.get("/api/stats").json()["total"] == 0
