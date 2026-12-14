"""Load Olist e-commerce CSVs from ./data into a local SQLite database."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
DB_PATH = ROOT_DIR / "olist_ecommerce.db"


def clean_column_name(name: str) -> str:
    cleaned = str(name).strip().lower()
    cleaned = cleaned.replace(" ", "_")
    cleaned = re.sub(r"[^a-z0-9_]", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "unnamed_column"


def table_name_from_csv(csv_path: Path) -> str:
    name = csv_path.stem.strip().lower().replace(" ", "_")
    name = re.sub(r"[^a-z0-9_]", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "unnamed_table"


def main() -> None:
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"Data folder not found: {DATA_DIR}")

    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")

    if DB_PATH.exists():
        DB_PATH.unlink()

    connection = sqlite3.connect(DB_PATH)
    try:
        print(f"Created SQLite database: {DB_PATH.name}\n")
        for csv_path in csv_files:
            table_name = table_name_from_csv(csv_path)
            df = pd.read_csv(csv_path)
            df.columns = [clean_column_name(col) for col in df.columns]
            df.to_sql(table_name, connection, if_exists="replace", index=False)
            print(f"Loaded table '{table_name}' with {len(df):,} rows.")
        print(f"\nSuccess: loaded {len(csv_files)} table(s) into {DB_PATH.name}.")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
