"""SQLite storage for nutrition estimates and prediction history."""

import csv
import math
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent
DATABASE_PATH = ROOT / "foodie.sqlite3"
NUTRITION_CSV = ROOT / "nutrition.csv"


def normalize_food_label(label: str) -> str:
    return "_".join(label.strip().lower().replace("-", " ").split())


@contextmanager
def _connect(database_path: Path = DATABASE_PATH) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(database_path: Path = DATABASE_PATH) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS nutrition (
                food_label TEXT PRIMARY KEY,
                kcal_per_100g REAL NOT NULL CHECK (kcal_per_100g > 0),
                source_note TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                food_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                portion_grams REAL NOT NULL,
                estimated_kcal REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        with NUTRITION_CSV.open(encoding="utf-8", newline="") as nutrition_file:
            nutrition_rows = csv.DictReader(nutrition_file)
            connection.executemany(
                """
                INSERT OR IGNORE INTO nutrition
                    (food_label, kcal_per_100g, source_note)
                VALUES (?, ?, ?)
                """,
                [
                    (
                        row["food_label"],
                        float(row["kcal_per_100g"]),
                        row["source_note"],
                    )
                    for row in nutrition_rows
                ],
            )


def get_nutrition(
    food_label: str, database_path: Path = DATABASE_PATH
) -> sqlite3.Row | None:
    normalized_label = normalize_food_label(food_label)
    with _connect(database_path) as connection:
        return connection.execute(
            "SELECT food_label, kcal_per_100g, source_note FROM nutrition "
            "WHERE food_label = ?",
            (normalized_label,),
        ).fetchone()


def list_nutrition(database_path: Path = DATABASE_PATH) -> list[sqlite3.Row]:
    with _connect(database_path) as connection:
        return connection.execute(
            "SELECT food_label, kcal_per_100g, source_note FROM nutrition "
            "ORDER BY food_label"
        ).fetchall()


def update_nutrition(
    food_label: str, kcal_per_100g: float, database_path: Path = DATABASE_PATH
) -> None:
    if not math.isfinite(kcal_per_100g) or kcal_per_100g <= 0:
        raise ValueError("kcal_per_100g must be a positive finite number")
    normalized_label = normalize_food_label(food_label)
    with _connect(database_path) as connection:
        result = connection.execute(
            "UPDATE nutrition SET kcal_per_100g = ?, "
            "source_note = 'User-adjusted estimate' WHERE food_label = ?",
            (kcal_per_100g, normalized_label),
        )
        if result.rowcount == 0:
            raise KeyError(f"No nutrition record found for {normalized_label}")


def calculate_calories(portion_grams: float, kcal_per_100g: float) -> float:
    if not math.isfinite(portion_grams) or portion_grams <= 0:
        raise ValueError("portion_grams must be a positive finite number")
    if not math.isfinite(kcal_per_100g) or kcal_per_100g <= 0:
        raise ValueError("kcal_per_100g must be a positive finite number")
    return round(portion_grams * kcal_per_100g / 100, 1)


def record_prediction(
    food_label: str,
    confidence: float,
    portion_grams: float,
    estimated_kcal: float,
    database_path: Path = DATABASE_PATH,
) -> None:
    normalized_label = normalize_food_label(food_label)
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO prediction_history
                (food_label, confidence, portion_grams, estimated_kcal)
            VALUES (?, ?, ?, ?)
            """,
            (normalized_label, confidence, portion_grams, estimated_kcal),
        )


def get_recent_predictions(
    limit: int = 10, database_path: Path = DATABASE_PATH
) -> list[sqlite3.Row]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    with _connect(database_path) as connection:
        return connection.execute(
            """
            SELECT food_label, confidence, portion_grams, estimated_kcal, created_at
            FROM prediction_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
