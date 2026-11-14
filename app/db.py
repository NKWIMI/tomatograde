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
    thumbnail     TEXT
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_label   ON predictions(label);
"""


class HistoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def add(self, *, filename: str | None, result: dict, latency_ms: float,
            needs_review: bool, thumbnail: str | None) -> int:
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO predictions (created_at, filename, label, confidence, top_k, latency_ms, needs_review, thumbnail)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (created, filename, result["prediction"], result["confidence"],
                 json.dumps(result["top_k"]), latency_ms, int(needs_review), thumbnail),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list(self, *, limit: int = 50, offset: int = 0, label: str | None = None,
             review_only: bool = False) -> dict:
        where, params = [], []
        if label:
            where.append("label = ?")
            params.append(label)
        if review_only:
            where.append("needs_review = 1")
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
            "total": agg["n"],
            "avg_confidence": round(agg["c"], 4) if agg["c"] is not None else None,
            "avg_latency_ms": round(agg["l"], 1) if agg["l"] is not None else None,
            "needs_review": agg["r"] or 0,
            "by_label": [{"label": r["label"], "count": r["n"], "avg_confidence": round(r["c"], 4)} for r in by_label],
            "per_day": per_day,
        }

    def clear(self) -> int:
        with self._lock:
            n = self._conn.execute("DELETE FROM predictions").rowcount
            self._conn.commit()
        return n

    @staticmethod
    def _row(r: sqlite3.Row, with_thumb: bool = True) -> dict:
        d = dict(r)
        d["top_k"] = json.loads(d["top_k"])
        d["needs_review"] = bool(d["needs_review"])
        if not with_thumb:
            d.pop("thumbnail", None)
        return d
