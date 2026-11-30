"""Prediction history stored in SQLite (Python standard library, no extra server needed)."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT    NOT NULL,
    filename      TEXT,
    label         TEXT    NOT NULL,
    confidence    REAL    NOT NULL,
    top_k         TEXT    NOT NULL,
    latency_ms    REAL    NOT NULL,
    needs_review  INTEGER NOT NULL,
    thumbnail     TEXT,
    review_reasons TEXT,
    human_label   TEXT,
    reviewed_at   TEXT,
    image_path    TEXT
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_label   ON predictions(label);
"""

# Columns added after the first release: older databases get them on startup.
NEW_COLUMNS = {"review_reasons": "TEXT", "human_label": "TEXT", "reviewed_at": "TEXT", "image_path": "TEXT"}

# Filters for list(): "pending" = waiting for a person, "reviewed" = a person answered.
STATUS_FILTERS = {
    "pending": "needs_review = 1 AND human_label IS NULL",
    "reviewed": "human_label IS NOT NULL",
}


class HistoryStore:
    def __init__(self, path: str | Path, image_dir: str | Path | None = None):
        """`image_dir`: where uploaded photos are kept for review and retraining (None = don't keep them)."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.image_dir = Path(image_dir) if image_dir else None
        if self.image_dir:
            self.image_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        existing = {r["name"] for r in self._conn.execute("PRAGMA table_info(predictions)")}
        for name, sql_type in NEW_COLUMNS.items():
            if name not in existing:
                self._conn.execute(f"ALTER TABLE predictions ADD COLUMN {name} {sql_type}")
        self._conn.commit()

    def add(self, *, filename: str | None, result: dict, latency_ms: float,
            needs_review: bool, thumbnail: str | None, review_reasons: list[str] | None = None,
            image_jpeg: bytes | None = None) -> int:
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO predictions (created_at, filename, label, confidence, top_k, latency_ms, needs_review,"
                " thumbnail, review_reasons) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (created, filename, result["prediction"], result["confidence"],
                 json.dumps(result["top_k"]), latency_ms, int(needs_review), thumbnail,
                 json.dumps(review_reasons or [])),
            )
            record_id = int(cur.lastrowid)
            if image_jpeg is not None and self.image_dir:
                name = f"{record_id}.jpg"
                (self.image_dir / name).write_bytes(image_jpeg)
                self._conn.execute("UPDATE predictions SET image_path = ? WHERE id = ?", (name, record_id))
            self._conn.commit()
            return record_id

    def get(self, record_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM predictions WHERE id = ?", (record_id,)).fetchone()
        return self._row(row) if row else None

    def image_file(self, record_id: int) -> Path | None:
        """The saved photo of a record, or None if it was not kept."""
        record = self.get(record_id)
        if not record or not record["image_path"] or not self.image_dir:
            return None
        f = self.image_dir / record["image_path"]
        return f if f.exists() else None

    def set_review(self, record_id: int, human_label: str | None) -> dict | None:
        """Save what a person says the grade really is (None undoes the review)."""
        reviewed_at = datetime.now(timezone.utc).isoformat(timespec="seconds") if human_label else None
        with self._lock:
            cur = self._conn.execute("UPDATE predictions SET human_label = ?, reviewed_at = ? WHERE id = ?",
                                     (human_label, reviewed_at, record_id))
            self._conn.commit()
        return self.get(record_id) if cur.rowcount else None

    def reviewed_rows(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM predictions WHERE human_label IS NOT NULL ORDER BY id").fetchall()
        return [self._row(r, with_thumb=False) for r in rows]

    def list(self, *, limit: int = 50, offset: int = 0, label: str | None = None,
             review_only: bool = False, status: str | None = None) -> dict:
        where, params = [], []
        if label:
            where.append("label = ?")
            params.append(label)
        if review_only:
            where.append("needs_review = 1")
        if status:
            where.append(STATUS_FILTERS[status])
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        with self._lock:
            total = self._conn.execute(f"SELECT COUNT(*) FROM predictions {clause}", params).fetchone()[0]
            rows = self._conn.execute(
                f"SELECT * FROM predictions {clause} ORDER BY id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return {"total": total, "items": [self._row(r) for r in rows]}

    def all_rows(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM predictions ORDER BY id").fetchall()
        return [self._row(r, with_thumb=False) for r in rows]

    def stats(self, days: int = 14) -> dict:
        with self._lock:
            agg = self._conn.execute(
                "SELECT COUNT(*) n, AVG(confidence) c, AVG(latency_ms) l, SUM(needs_review) r FROM predictions"
            ).fetchone()
            by_label = self._conn.execute(
                "SELECT label, COUNT(*) n, AVG(confidence) c FROM predictions GROUP BY label ORDER BY n DESC"
            ).fetchall()
            since = (datetime.now(timezone.utc) - timedelta(days=days - 1)).date().isoformat()
            daily = self._conn.execute(
                "SELECT substr(created_at, 1, 10) d, COUNT(*) n FROM predictions WHERE created_at >= ? GROUP BY d",
                (since,),
            ).fetchall()
        counts = {r["d"]: r["n"] for r in daily}
        today = datetime.now(timezone.utc).date()
        per_day = [
            {"date": (d := (today - timedelta(days=i)).isoformat()), "count": counts.get(d, 0)}
            for i in range(days - 1, -1, -1)
        ]
        return {
            "review": self.review_stats(),
            "total": agg["n"],
            "avg_confidence": round(agg["c"], 4) if agg["c"] is not None else None,
            "avg_latency_ms": round(agg["l"], 1) if agg["l"] is not None else None,
            "needs_review": agg["r"] or 0,
            "by_label": [{"label": r["label"], "count": r["n"], "avg_confidence": round(r["c"], 4)} for r in by_label],
            "per_day": per_day,
        }

    def review_stats(self) -> dict:
        """How often the model agrees with the people who reviewed its grades.

        Agreement is split by whether the model flagged the photo itself: the flagged
        photos are the hard ones, so mixing them would hide how good the confident
        grades really are.
        """
        with self._lock:
            pending = self._conn.execute(
                f"SELECT COUNT(*) FROM predictions WHERE {STATUS_FILTERS['pending']}").fetchone()[0]
            groups = self._conn.execute(
                "SELECT needs_review, COUNT(*) n, SUM(label = human_label) agree FROM predictions"
                " WHERE human_label IS NOT NULL GROUP BY needs_review").fetchall()
            pairs = self._conn.execute(
                "SELECT label, human_label, COUNT(*) n FROM predictions WHERE human_label IS NOT NULL"
                " GROUP BY label, human_label ORDER BY label, human_label").fetchall()
        by_flag = {bool(g["needs_review"]): (g["n"], g["agree"] or 0) for g in groups}

        def rate(n, agree):
            return round(agree / n, 4) if n else None

        flagged, confident = by_flag.get(True, (0, 0)), by_flag.get(False, (0, 0))
        n_all, agree_all = flagged[0] + confident[0], flagged[1] + confident[1]
        return {
            "pending": pending,
            "reviewed": n_all,
            "agreement": rate(n_all, agree_all),
            "flagged": {"reviewed": flagged[0], "agreement": rate(*flagged)},
            "confident": {"reviewed": confident[0], "agreement": rate(*confident)},
            "confusion": [{"model": p["label"], "human": p["human_label"], "count": p["n"]} for p in pairs],
        }

    def clear(self) -> int:
        with self._lock:
            n = self._conn.execute("DELETE FROM predictions").rowcount
            self._conn.commit()
            if self.image_dir:
                for f in self.image_dir.glob("*.jpg"):
                    f.unlink(missing_ok=True)
        return n

    @staticmethod
    def _row(r: sqlite3.Row, with_thumb: bool = True) -> dict:
        d = dict(r)
        d["top_k"] = json.loads(d["top_k"])
        d["needs_review"] = bool(d["needs_review"])
        d["review_reasons"] = json.loads(d["review_reasons"]) if d.get("review_reasons") else []
        if not with_thumb:
            d.pop("thumbnail", None)
        return d
