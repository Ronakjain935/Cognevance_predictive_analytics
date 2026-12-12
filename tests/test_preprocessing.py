"""Unit tests for data cleaning, validation, and chronological sorting."""

from pathlib import Path

import pandas as pd
import pytest

from src.preprocessing import save_cleaned_data, validate_and_clean_data


def test_validate_and_clean_data_removes_invalid_and_keeps_zero_sales() -> None:
    raw = pd.DataFrame(
        {
            "date": ["2017-01-02", "2017-01-01", "bad-date", "2017-01-03", "2017-01-01", "2017-01-04"],
            "store": [1, 1, 1, 0, 1, 1],
            "item": [1, 1, 1, 1, 1, 2],
            "sales": [15, 0, 10, 8, 99, -5],
        }
    )
    cleaned, summary = validate_and_clean_data(raw)

    # Valid rows: (2017-01-01, 1, 1, 0) and (2017-01-02, 1, 1, 15)
    # Removed: bad-date (1), store=0 (1), duplicate key (2017-01-01,1,1) (1), negative sales (1)
    assert len(cleaned) == 2
    assert summary["invalid_dates_removed"] == 1
    assert summary["invalid_ids_removed"] == 1
    assert summary["negative_sales_removed"] == 1
    assert summary["key_duplicates_removed"] == 1
    assert cleaned["sales"].tolist() == [0, 15]
    assert pd.api.types.is_datetime64_any_dtype(cleaned["date"])


def test_validate_and_clean_data_empty_raises() -> None:
    empty_df = pd.DataFrame(columns=["date", "store", "item", "sales"])
    with pytest.raises(ValueError, match="empty"):
        validate_and_clean_data(empty_df)


def test_save_cleaned_data_creates_csv(tmp_path: Path) -> None:
    raw = pd.DataFrame(
        {"date": ["2017-01-01"], "store": [1], "item": [1], "sales": [25]}
    )
    cleaned, _ = validate_and_clean_data(raw)
    out_file = save_cleaned_data(cleaned, output_path=tmp_path / "cleaned.csv")

    assert out_file.exists()
    reloaded = pd.read_csv(out_file)
    assert reloaded.loc[0, "date"] == "2017-01-01"
    assert reloaded.loc[0, "sales"] == 25
