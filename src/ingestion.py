"""
Unions the five monthly CSV files into one parquet file and validates the result.

Source: "eCommerce Events History in Cosmetics Shop" (Kaggle, Michael Kechinov / REES46),
https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop
Expected files in data/raw/: 2019-Oct.csv, 2019-Nov.csv, 2019-Dec.csv, 2020-Jan.csv, 2020-Feb.csv

Run from the project root (or anywhere; paths resolve from this file):
    python -m src.ingestion
"""

from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data/raw"
MASTER_PATH = PROJECT_ROOT / "data/processed/master_events.parquet"

EXPECTED_FILES = ["2019-Oct.csv", "2019-Nov.csv", "2019-Dec.csv", "2020-Jan.csv", "2020-Feb.csv"]
EXPECTED_COLUMNS = [
    "event_time", "event_type", "product_id", "category_id", "category_code",
    "brand", "price", "user_id", "user_session",
]
EXPECTED_EVENT_TYPES = {"view", "cart", "remove_from_cart", "purchase"}


def connect() -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB connection; hides the progress bar where that is allowed."""
    conn = duckdb.connect()
    try:
        conn.execute("SET enable_progress_bar = false")
    except duckdb.Error:
        pass  # Jupyter without ipywidgets refuses to change the setting
    return conn


def build_master(raw_dir: Path = RAW_DIR, out_path: Path = MASTER_PATH) -> None:
    missing = [f for f in EXPECTED_FILES if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"missing raw files in {raw_dir}: {missing}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    files = [(raw_dir / f).as_posix() for f in EXPECTED_FILES]
    duckdb.sql(f"""
        COPY (
            SELECT * FROM read_csv_auto({files})
        ) TO '{out_path.as_posix()}' (FORMAT PARQUET);
    """)


def validate_master(path: Path = MASTER_PATH) -> dict:
    """Checks schema, event types and date coverage; returns basic counts."""
    conn = connect()
    source = f"'{Path(path).as_posix()}'"

    columns = [row[0] for row in conn.sql(f"DESCRIBE SELECT * FROM {source}").fetchall()]
    if columns != EXPECTED_COLUMNS:
        raise ValueError(f"unexpected columns: {columns}")

    event_types = {row[0] for row in conn.sql(f"SELECT DISTINCT event_type FROM {source}").fetchall()}
    if event_types != EXPECTED_EVENT_TYPES:
        raise ValueError(f"unexpected event types: {event_types}")

    rows, start, end = conn.sql(
        f"SELECT COUNT(*), MIN(event_time), MAX(event_time) FROM {source}"
    ).fetchone()
    months = conn.sql(
        f"SELECT COUNT(DISTINCT DATE_TRUNC('month', event_time)) FROM {source}"
    ).fetchone()[0]
    if months != len(EXPECTED_FILES):
        raise ValueError(f"expected {len(EXPECTED_FILES)} months of events, found {months}")

    return {"rows": rows, "start": start, "end": end}


if __name__ == "__main__":
    print("Starting ingestion (about a minute)...")
    build_master()
    summary = validate_master()
    print(f"Saved {MASTER_PATH}: {summary['rows']:,} events, {summary['start']} to {summary['end']}")
