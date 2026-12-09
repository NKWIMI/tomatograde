"""TomatoGrade: FastAPI service for tomato quality inspection."""
from __future__ import annotations

import csv
import io
import logging
import os
import time
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from app.db import HistoryStore
from app.model import TomatoGate, TomatoGrader, make_thumbnail, make_training_copy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tomato-grader")

MODEL_PATH = os.getenv("MODEL_PATH", "model/tomato_grader.pt")
DB_PATH = os.getenv("DB_PATH", "storage/history.db")
# Uploaded photos are kept (small JPEG copies) so people can review them and export them
# for retraining. Set SAVE_IMAGES=0 to keep only the thumbnails.
SAVE_IMAGES = os.getenv("SAVE_IMAGES", "1") != "0"
IMAGE_DIR = os.getenv("IMAGE_DIR", "storage/images")
NOT_TOMATO_LABEL = "not_tomato"  # reviewers can use it when the tomato gate missed an image
REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "0.85"))
# "Is this a tomato?" gate (general ImageNet model). Set TOMATO_GATE=0 to turn it off.
TOMATO_GATE = os.getenv("TOMATO_GATE", "1") != "0"
TOMATO_GATE_THRESHOLD = float(os.getenv("TOMATO_GATE_THRESHOLD", "0.05"))
# Optional override of the "unusual photo" threshold stored in the checkpoint.
_unusual_env = os.getenv("UNUSUAL_THRESHOLD")
UNUSUAL_THRESHOLD = float(_unusual_env) if _unusual_env else None
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB per image
MAX_PIXELS = 50_000_000  # 50 megapixels: larger than any phone photo; stops tiny files that decode huge
MAX_BATCH = 20
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
STATIC_DIR = Path(__file__).parent / "static"

state: dict = {"grader": None, "load_error": None, "gate_error": None, "history": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["history"] = HistoryStore(DB_PATH, image_dir=IMAGE_DIR if SAVE_IMAGES else None)
    gate = None
    if TOMATO_GATE:
        try:
            gate = TomatoGate(threshold=TOMATO_GATE_THRESHOLD)
        except Exception as exc:  # e.g. no internet to download the weights: grade without the gate
            state["gate_error"] = str(exc)
            log.error("Tomato gate failed to load, non-tomato images will not be rejected: %s", exc)
    try:
        g = state["grader"] = TomatoGrader(MODEL_PATH, gate=gate)
        log.info("Model loaded: %s, classes=%s, tomato gate=%s, unusual-photo check=%s", g.arch, g.classes,
                 "on" if g.tomato_check_enabled else "off",
                 "on" if g.unusual_check_enabled else "off (not calibrated)")
    except Exception as exc:  # keep the server up so /health can report the problem
        state["grader"], state["load_error"] = None, str(exc)
        log.error("Model failed to load: %s", exc)
    yield


app = FastAPI(
    title="TomatoGrade API",
    description="Tomato quality inspection with a CNN: grading, Grad-CAM explanations, history and statistics.",
    version="2.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---------- Pages ----------
def _page(name: str):
    return FileResponse(STATIC_DIR / f"{name}.html")


@app.get("/", include_in_schema=False)
def page_grader():
    return _page("index")


@app.get("/history", include_in_schema=False)
def page_history():
    return _page("history")


@app.get("/review", include_in_schema=False)
def page_review():
    return _page("review")


@app.get("/dashboard", include_in_schema=False)
def page_dashboard():
    return _page("dashboard")


@app.get("/about", include_in_schema=False)
def page_about():
    return _page("about")


# ---------- API ----------
def _grader() -> TomatoGrader:
    if state["grader"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check /health.")
    return state["grader"]


async def _grade_upload(file: UploadFile, explain: bool) -> dict:
    grader = _grader()
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail=f"{file.filename}: please upload a JPEG, PNG or WEBP image.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)  # never hold more than the limit in memory
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"{file.filename}: image is too large (max 5 MB).")
    try:
        width, height = Image.open(io.BytesIO(data)).size  # reads the header only, not the pixels
    except (OSError, Image.DecompressionBombError):  # not an image, or cut off before its size
        raise HTTPException(status_code=400, detail=f"{file.filename}: not a valid image.")
    if width * height > MAX_PIXELS:
        raise HTTPException(status_code=413, detail=f"{file.filename}: image has too many pixels "
                                                    f"({width}x{height}); please send a photo under 50 megapixels.")

    start = time.perf_counter()
    try:
        result = grader.predict(data, explain=explain, ood_threshold=UNUSUAL_THRESHOLD)
    except OSError:  # not an image, or a truncated or corrupt one
        raise HTTPException(status_code=400, detail=f"{file.filename}: not a valid image.")

    if result["is_tomato"] is False:  # rejected images are not graded or saved to history
        log.info("rejected filename=%s produce_prob=%.3f", file.filename, result["produce_prob"])
        raise HTTPException(status_code=422, detail=f"{file.filename}: this does not look like a tomato. "
                                                    "Please upload a clear photo of one tomato.")
    thumb = make_thumbnail(data)
    image_copy = make_training_copy(data) if SAVE_IMAGES else None
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    review_reasons = []
    if result["confidence"] < REVIEW_THRESHOLD:
        review_reasons.append("low_confidence")
    if result["unusual"]:
        review_reasons.append("unusual_photo")
    needs_review = bool(review_reasons)
    record_id = state["history"].add(filename=file.filename, result=result, latency_ms=latency_ms,
                                     needs_review=needs_review, thumbnail=thumb,
                                     review_reasons=review_reasons, image_jpeg=image_copy)
    log.info("id=%s prediction=%s confidence=%.3f review=%s latency_ms=%s",
             record_id, result["prediction"], result["confidence"], review_reasons or False, latency_ms)
    return {"id": record_id, "filename": file.filename, **result,
            "needs_review": needs_review, "review_reasons": review_reasons, "latency_ms": latency_ms}


@app.get("/health", tags=["system"])
def health():
    grader = state["grader"]
    return {
        "status": "ok" if grader else "model_not_loaded",
        "model": grader.arch if grader else None,
        "classes": grader.classes if grader else None,
        "tomato_check": grader.tomato_check_enabled if grader else None,
        "unusual_check": grader.unusual_check_enabled if grader else None,
        "error": state["load_error"],
        "tomato_check_error": state["gate_error"],
    }


@app.get("/api/model", tags=["system"])
def model_info():
    g = _grader()
    return {"architecture": g.arch, "classes": g.classes, "num_parameters": g.num_parameters,
            "val_accuracy": g.val_accuracy, "review_threshold": REVIEW_THRESHOLD,
            "review_labels": [*g.classes, NOT_TOMATO_LABEL], "save_images": SAVE_IMAGES,
            "tomato_check": g.tomato_check_enabled,
            "tomato_gate_threshold": g.gate.threshold if g.gate else None,
            "unusual_check": g.unusual_check_enabled,
            "unusual_threshold": UNUSUAL_THRESHOLD if UNUSUAL_THRESHOLD is not None else g.ood_threshold,
            "input_size": 224, "max_batch": MAX_BATCH}


@app.post("/api/predict", tags=["grading"])
async def predict(file: UploadFile = File(...), explain: bool = Form(False)):
    """Grade one image. Set `explain=true` to also get a Grad-CAM heatmap."""
    return await _grade_upload(file, explain)


@app.post("/api/predict/batch", tags=["grading"])
async def predict_batch(files: list[UploadFile] = File(...)):
    """Grade up to 20 images at once. Invalid files are reported without stopping the batch."""
    if len(files) > MAX_BATCH:
        raise HTTPException(status_code=413, detail=f"Maximum {MAX_BATCH} images per batch.")
    results, errors = [], []
    for f in files:
        try:
            results.append(await _grade_upload(f, explain=False))
        except HTTPException as exc:
            if exc.status_code == 503:
                raise
            errors.append({"filename": f.filename, "error": exc.detail})
    return {"results": results, "errors": errors}


@app.get("/api/history", tags=["history"])
def history(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
            label: str | None = None, review_only: bool = False,
            status: Literal["pending", "reviewed"] | None = None):
    """`status=pending`: flagged and waiting for a person. `status=reviewed`: a person gave the true grade."""
    return state["history"].list(limit=limit, offset=offset, label=label, review_only=review_only, status=status)


def _csv_safe(value):
    """Uploaded file names go into CSV files that people open in Excel. A cell starting with
    = + - @ (or a tab/carriage return) would run as a formula there, so it is prefixed with '."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


@app.get("/api/history/export.csv", tags=["history"])
def export_csv():
    rows = state["history"].all_rows()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "created_at_utc", "filename", "grade", "confidence", "needs_review", "latency_ms",
                     "review_reasons", "human_label", "reviewed_at_utc"])
    for r in rows:
        writer.writerow([r["id"], r["created_at"], _csv_safe(r["filename"]), r["label"], r["confidence"],
                         r["needs_review"], r["latency_ms"], ";".join(r["review_reasons"]),
                         r["human_label"] or "", r["reviewed_at"] or ""])
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=tomato_history.csv"})


# ---------- Human review ----------
class ReviewIn(BaseModel):
    label: str | None  # the true grade, "not_tomato", or null to undo the review


@app.post("/api/history/{record_id}/review", tags=["review"])
def review(record_id: int, body: ReviewIn):
    """Record what a person says the grade really is. Send `{"label": null}` to undo."""
    allowed = [*_grader().classes, NOT_TOMATO_LABEL]
    if body.label is not None and body.label not in allowed:
        raise HTTPException(status_code=422, detail=f"label must be one of {allowed} or null.")
    record = state["history"].set_review(record_id, body.label)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Inspection #{record_id} not found.")
    log.info("review id=%s model=%s human=%s", record_id, record["label"], body.label)
    return record


@app.get("/api/history/{record_id}/image", tags=["review"])
def record_image(record_id: int):
    """The saved photo of an inspection (only when SAVE_IMAGES is on)."""
    f = state["history"].image_file(record_id)
    if f is None:
        raise HTTPException(status_code=404, detail=f"No saved photo for inspection #{record_id}.")
    return FileResponse(f, media_type="image/jpeg")


@app.get("/api/review/export.zip", tags=["review"])
def export_reviewed():
    """Every reviewed photo, sorted into one folder per true grade (the layout train.py reads),
    plus labels.csv with what the model said and what the person said."""
    rows = state["history"].reviewed_rows()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        table = io.StringIO()
        w = csv.writer(table)
        w.writerow(["file", "id", "original_filename", "model_grade", "model_confidence", "needs_review",
                    "review_reasons", "human_label"])
        for r in rows:
            f = state["history"].image_file(r["id"])
            arcname = f"{r['human_label']}/{r['id']}.jpg" if f else ""
            if f:
                z.write(f, arcname)
            w.writerow([arcname, r["id"], _csv_safe(r["filename"]), r["label"], r["confidence"], r["needs_review"],
                        ";".join(r["review_reasons"]), r["human_label"]])
        z.writestr("labels.csv", table.getvalue())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f"attachment; filename=tomatograde_reviewed_{stamp}.zip"})


@app.delete("/api/history", tags=["history"])
def clear_history():
    return {"deleted": state["history"].clear()}


@app.get("/api/stats", tags=["history"])
def stats(days: int = Query(14, ge=1, le=90)):
    return state["history"].stats(days=days)
