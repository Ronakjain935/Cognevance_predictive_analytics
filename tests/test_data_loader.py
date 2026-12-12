"""Unit tests for dataset detection, loading, and schema validation."""

from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import detect_training_csv, load_raw_dataset


def test_detect_training_csv_prefers_train_csv(tmp_path: Path) -> None:
    pd.DataFrame(
        {"date": ["2017-01-01"], "store": [1], "item": [1], "sales": [10]}
    ).to_csv(tmp_path / "other.csv", index=False)
    pd.DataFrame(
        {"date": ["2017-01-01"], "store": [1], "item": [1], "sales": [20]}
    ).to_csv(tmp_path / "train.csv", index=False)

    detected = detect_training_csv(tmp_path)
    assert detected.name == "train.csv"


def test_load_raw_dataset_valid_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "train.csv"
    pd.DataFrame(
        {"date": ["2017-01-01", "2017-01-02"], "store": [1, 1], "item": [1, 1], "sales": [12, 15]}
    ).to_csv(csv_path, index=False)

    df = load_raw_dataset(filepath=csv_path)
    assert df.shape == (2, 4)
    assert df.columns.tolist() == ["date", "store", "item", "sales"]


def test_load_raw_dataset_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(filepath=tmp_path / "nonexistent.csv")


def test_load_raw_dataset_missing_columns_raises(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"date": ["2017-01-01"], "store": [1], "item": [1]}).to_csv(
        bad_csv, index=False
    )
    with pytest.raises(ValueError, match="Missing required columns"):
        load_raw_dataset(filepath=bad_csv)


def test_load_raw_dataset_empty_file_raises(tmp_path: Path) -> None:
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_raw_dataset(filepath=empty_csv)
