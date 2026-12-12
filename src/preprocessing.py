"""Data cleaning, validation, chronological sorting, and preprocessing summary."""

from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.config import CLEANED_DATA_PATH, REQUIRED_COLUMNS, ensure_directories
from src.data_loader import load_raw_dataset
from src.utils import get_logger

logger = get_logger(__name__)


def validate_and_clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean and validate historical retail sales records without discarding valid data.

    Steps performed:
    1. Validate non-empty DataFrame and required columns.
    2. Parse 'date' into datetime and drop rows with unparseable dates.
    3. Convert 'store', 'item', and 'sales' to numeric and drop rows with missing values.
    4. Validate that store/item IDs are positive integers and sales >= 0.
    5. Detect and remove exact or key-level (date, store, item) duplicates.
    6. Sort records chronologically by date, store, and item.
    """
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty; cannot preprocess.")

    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip()

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in cleaned.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns for preprocessing: {missing_columns}")

    # Keep only the required columns in a consistent order
    cleaned = cleaned[REQUIRED_COLUMNS].copy()
    raw_rows = int(len(cleaned))
    raw_missing = {col: int(cleaned[col].isna().sum()) for col in REQUIRED_COLUMNS}
    exact_duplicates_raw = int(cleaned.duplicated().sum())

    # 1. Parse dates safely
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    invalid_dates_count = int(cleaned["date"].isna().sum())
    if invalid_dates_count > 0:
        logger.warning("Dropping %d rows with invalid/unparseable dates.", invalid_dates_count)
        cleaned = cleaned.dropna(subset=["date"])

    # 2. Enforce numeric types on store, item, sales
    for col in ("store", "item", "sales"):
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    missing_numeric_mask = cleaned[["store", "item", "sales"]].isna().any(axis=1)
    invalid_numeric_count = int(missing_numeric_mask.sum())
    if invalid_numeric_count > 0:
        logger.warning(
            "Dropping %d rows with missing or non-numeric store/item/sales.",
            invalid_numeric_count,
        )
        cleaned = cleaned.loc[~missing_numeric_mask].copy()

    # 3. Validate store & item identifiers (must be positive whole numbers)
    valid_id_mask = (
        (cleaned["store"] >= 1)
        & (cleaned["item"] >= 1)
        & (cleaned["store"] % 1 == 0)
        & (cleaned["item"] % 1 == 0)
    )
    invalid_id_count = int((~valid_id_mask).sum())
    if invalid_id_count > 0:
        logger.warning("Dropping %d rows with invalid store/item IDs.", invalid_id_count)
        cleaned = cleaned.loc[valid_id_mask].copy()

    # 4. Validate sales values (must be non-negative; 0 sales is valid)
    negative_sales_mask = cleaned["sales"] < 0
    negative_sales_count = int(negative_sales_mask.sum())
    if negative_sales_count > 0:
        logger.warning("Dropping %d rows with negative sales.", negative_sales_count)
        cleaned = cleaned.loc[~negative_sales_mask].copy()

    if cleaned.empty:
        raise ValueError("All rows were removed during validation; no valid records remain.")

    # 5. Cast identifiers cleanly
    cleaned["store"] = cleaned["store"].astype("int64")
    cleaned["item"] = cleaned["item"].astype("int64")
    if (cleaned["sales"] % 1 == 0).all():
        cleaned["sales"] = cleaned["sales"].astype("int64")
    else:
        cleaned["sales"] = cleaned["sales"].astype("float64")

    # 6. Remove duplicate (date, store, item) rows if present
    key_duplicates_count = int(cleaned.duplicated(subset=["date", "store", "item"]).sum())
    if key_duplicates_count > 0:
        logger.warning(
            "Removing %d duplicate (date, store, item) records (keeping first).",
            key_duplicates_count,
        )
        cleaned = cleaned.drop_duplicates(subset=["date", "store", "item"], keep="first")

    # 7. Sort chronologically for time-series consistency
    cleaned = cleaned.sort_values(["date", "store", "item"]).reset_index(drop=True)

    summary: dict[str, Any] = {
        "raw_rows": raw_rows,
        "cleaned_rows": int(len(cleaned)),
        "rows_removed": int(raw_rows - len(cleaned)),
        "raw_missing_values": raw_missing,
        "invalid_dates_removed": invalid_dates_count,
        "invalid_numeric_removed": invalid_numeric_count,
        "invalid_ids_removed": invalid_id_count,
        "negative_sales_removed": negative_sales_count,
        "exact_duplicates_raw": exact_duplicates_raw,
        "key_duplicates_removed": key_duplicates_count,
        "date_min": cleaned["date"].min().strftime("%Y-%m-%d"),
        "date_max": cleaned["date"].max().strftime("%Y-%m-%d"),
        "unique_stores": int(cleaned["store"].nunique()),
        "unique_items": int(cleaned["item"].nunique()),
        "total_sales": float(cleaned["sales"].sum()),
        "mean_sales": round(float(cleaned["sales"].mean()), 4),
        "min_sales": float(cleaned["sales"].min()),
        "max_sales": float(cleaned["sales"].max()),
    }
    return cleaned, summary


def save_cleaned_data(df: pd.DataFrame, output_path: Path = CLEANED_DATA_PATH) -> Path:
    """Save the cleaned dataset to CSV in ISO date format."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df_to_save = df.copy()
    df_to_save["date"] = pd.to_datetime(df_to_save["date"]).dt.strftime("%Y-%m-%d")
    df_to_save.to_csv(path, index=False)
    logger.info("Saved cleaned dataset (%d rows) to %s", len(df_to_save), path)
    return path


def run_preprocessing(
    filepath: Optional[Path] = None,
    output_path: Path = CLEANED_DATA_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full data loading, cleaning, validation, and export pipeline."""
    ensure_directories()
    raw_df = load_raw_dataset(filepath=filepath)
    cleaned_df, summary = validate_and_clean_data(raw_df)
    save_cleaned_data(cleaned_df, output_path=output_path)
    return cleaned_df, summary


if __name__ == "__main__":
    _, prep_summary = run_preprocessing()
    print("\n=== PREPROCESSING SUMMARY ===")
    for key, value in prep_summary.items():
        print(f"{key}: {value}")
