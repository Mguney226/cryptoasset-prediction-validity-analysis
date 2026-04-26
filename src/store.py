"""SQLite persistence for locked predictions."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY,
  period_start_ts TEXT NOT NULL UNIQUE,    -- ISO8601 UTC of the 15-min period start
  locked_at_ts TEXT NOT NULL,              -- when the prediction was committed
  predicted_direction TEXT NOT NULL,       -- 'OVER' | 'UNDER'
  weighted_ratio REAL NOT NULL,            -- EMA ratio at lock time
  previous_close REAL NOT NULL,            -- Chainlink price at period start (the reference)
  source_window TEXT NOT NULL,             -- 'short' | 'medium'
  actual_close REAL,                       -- Chainlink price at period end
  actual_direction TEXT,                   -- 'OVER' | 'UNDER' | 'FLAT'
  hit INTEGER                              -- 0 | 1 | NULL until scored
);

CREATE INDEX IF NOT EXISTS idx_predictions_period ON predictions(period_start_ts);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, db_path: Path | str):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        c = sqlite3.connect(self.db_path)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def has_prediction(self, period_start: datetime) -> bool:
        with self._conn() as c:
            row = c.execute(
                "SELECT 1 FROM predictions WHERE period_start_ts=? LIMIT 1",
                (period_start.isoformat(),),
            ).fetchone()
            return row is not None

    def record_prediction(
        self,
        period_start: datetime,
        direction: str,
        weighted_ratio: float,
        previous_close: float,
        source_window: str,
    ) -> None:
        with self._conn() as c:
            c.execute(
                """
                INSERT OR IGNORE INTO predictions
                  (period_start_ts, locked_at_ts, predicted_direction,
                   weighted_ratio, previous_close, source_window)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    period_start.isoformat(),
                    _now_iso(),
                    direction,
                    weighted_ratio,
                    previous_close,
                    source_window,
                ),
            )

    def score_prediction(self, period_start: datetime, actual_close: float) -> None:
        with self._conn() as c:
            row = c.execute(
                "SELECT predicted_direction, previous_close FROM predictions "
                "WHERE period_start_ts=? AND hit IS NULL",
                (period_start.isoformat(),),
            ).fetchone()
            if not row:
                return
            prev = float(row["previous_close"])
            predicted = row["predicted_direction"]
            if actual_close > prev:
                actual = "OVER"
            elif actual_close < prev:
                actual = "UNDER"
            else:
                actual = "FLAT"
            hit = 1 if actual == predicted else 0
            c.execute(
                "UPDATE predictions "
                "SET actual_close=?, actual_direction=?, hit=? "
                "WHERE period_start_ts=?",
                (actual_close, actual, hit, period_start.isoformat()),
            )

    def predictions_by_period(self) -> dict[str, dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM predictions").fetchall()
            return {r["period_start_ts"]: dict(r) for r in rows}

    def pending_predictions(self) -> list[dict]:
        """Predictions still awaiting scoring (hit IS NULL)."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM predictions WHERE hit IS NULL ORDER BY period_start_ts"
            ).fetchall()
            return [dict(r) for r in rows]

    def hit_rate(self) -> tuple[int, int]:
        with self._conn() as c:
            row = c.execute(
                "SELECT COALESCE(SUM(hit), 0) AS hits, COUNT(*) AS total "
                "FROM predictions WHERE hit IS NOT NULL"
            ).fetchone()
            return int(row["hits"]), int(row["total"])
