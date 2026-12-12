"""Shared logging, JSON I/O, and SQLite prediction history utilities."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Optional

from src.config import DATABASE_PATH


def get_logger(name: str) -> logging.Logger:
    """Return a consistently formatted console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


logger = get_logger(__name__)


def save_json(data: Any, filepath: Path) -> Path:
    """Serialize a Python object to a formatted JSON file."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)
    return path


def load_json(filepath: Path) -> Any:
    """Load JSON data from disk with clear error handling."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def init_prediction_db(db_path: Path = DATABASE_PATH) -> Path:
    """Create the SQLite prediction_history table if it does not already exist."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with sqlite3.connect(path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_history (
                    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    store_id INTEGER NOT NULL,
                    item_id INTEGER NOT NULL,
                    forecast_date TEXT NOT NULL,
                    predicted_sales REAL NOT NULL,
                    forecast_method TEXT NOT NULL
                )
                """
            )
            conn.commit()
    except sqlite3.Error as exc:
        logger.error("Failed to initialize prediction database '%s': %s", path, exc)
        raise RuntimeError(f"Database initialization error: {exc}") from exc
    return path


def save_prediction_record(
    store_id: int,
    item_id: int,
    forecast_date: str,
    predicted_sales: float,
    forecast_method: str,
    db_path: Path = DATABASE_PATH,
) -> int:
    """Insert a single prediction record into SQLite and return its prediction_id."""
    path = init_prediction_db(db_path)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    try:
        with sqlite3.connect(path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO prediction_history (
                    timestamp, store_id, item_id, forecast_date, predicted_sales, forecast_method
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    int(store_id),
                    int(item_id),
                    str(forecast_date),
                    round(float(predicted_sales), 2),
                    str(forecast_method),
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)
    except sqlite3.Error as exc:
        logger.error("Failed to save prediction record: %s", exc)
        raise RuntimeError(f"Failed to save prediction record: {exc}") from exc


def save_forecast_batch(
    store_id: int,
    item_id: int,
    daily_forecasts: list[dict[str, Any]],
    forecast_method: str,
    db_path: Path = DATABASE_PATH,
) -> int:
    """Insert multiple daily forecast records in a single atomic transaction."""
    if not daily_forecasts:
        return 0
    path = init_prediction_db(db_path)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    rows = [
        (
            now_iso,
            int(store_id),
            int(item_id),
            str(item["date"]),
            round(float(item["predicted_sales"]), 2),
            str(forecast_method),
        )
        for item in daily_forecasts
    ]
    try:
        with sqlite3.connect(path) as conn:
            conn.executemany(
                """
                INSERT INTO prediction_history (
                    timestamp, store_id, item_id, forecast_date, predicted_sales, forecast_method
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
            return len(rows)
    except sqlite3.Error as exc:
        logger.error("Failed to save forecast batch: %s", exc)
        raise RuntimeError(f"Failed to save forecast batch: {exc}") from exc


def get_prediction_history(
    limit: int = 100,
    store_id: Optional[int] = None,
    item_id: Optional[int] = None,
    db_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    """Retrieve recent saved predictions ordered newest-first, with optional filters."""
    path = init_prediction_db(db_path)
    query = (
        "SELECT prediction_id, timestamp, store_id, item_id, forecast_date, "
        "predicted_sales, forecast_method FROM prediction_history"
    )
    clauses: list[str] = []
    params: list[Any] = []
    if store_id is not None:
        clauses.append("store_id = ?")
        params.append(int(store_id))
    if item_id is not None:
        clauses.append("item_id = ?")
        params.append(int(item_id))
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY prediction_id DESC LIMIT ?"
    params.append(max(1, int(limit)))

    try:
        with sqlite3.connect(path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]
    except sqlite3.Error as exc:
        logger.error("Failed to read prediction history: %s", exc)
        raise RuntimeError(f"Failed to retrieve prediction history: {exc}") from exc


def clear_prediction_history(db_path: Path = DATABASE_PATH) -> int:
    """Delete all stored prediction history records and return count removed."""
    path = init_prediction_db(db_path)
    try:
        with sqlite3.connect(path) as conn:
            cursor = conn.execute("DELETE FROM prediction_history")
            conn.commit()
            return int(cursor.rowcount)
    except sqlite3.Error as exc:
        logger.error("Failed to clear prediction history: %s", exc)
        raise RuntimeError(f"Failed to clear prediction history: {exc}") from exc


def check_database_health(db_path: Path = DATABASE_PATH) -> bool:
    """Verify SQLite database connectivity and schema availability."""
    try:
        path = init_prediction_db(db_path)
        with sqlite3.connect(path) as conn:
            conn.execute("SELECT 1 FROM prediction_history LIMIT 1").fetchall()
        return True
    except Exception:
        return False


if __name__ == "__main__":
    db_file = init_prediction_db()
    print(f"Initialized SQLite DB at: {db_file}")
    print("Database healthy:", check_database_health(db_file))
    rec_id = save_prediction_record(
        store_id=1,
        item_id=1,
        forecast_date="2018-01-01",
        predicted_sales=13.97,
        forecast_method="single_day_prediction (Random Forest Regressor)",
        db_path=db_file,
    )
    print(f"Inserted sample record id={rec_id}")
    print("Recent records:", get_prediction_history(limit=5, db_path=db_file))
    deleted = clear_prediction_history(db_path=db_file)
    print(f"Cleaned up {deleted} verification sample record(s).")
