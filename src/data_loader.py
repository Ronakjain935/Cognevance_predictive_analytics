"""Dataset detection, loading, and schema validation utilities."""

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import DATASET_DIR, REQUIRED_COLUMNS
from src.utils import get_logger

logger = get_logger(__name__)


def detect_training_csv(dataset_dir: Path = DATASET_DIR) -> Path:
    """
    Detect the training CSV inside dataset_dir by inspecting CSV headers.

    Prefers 'train.csv' when multiple CSV files contain all required columns.
    """
    directory = Path(dataset_dir)
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {directory}")

    csv_files = sorted(directory.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in dataset directory: {directory}")

    matching_files: list[Path] = []
    for csv_path in csv_files:
        try:
            header_cols = pd.read_csv(csv_path, nrows=0).columns.str.strip().tolist()
        except Exception as exc:
            logger.warning("Skipping unreadable CSV '%s': %s", csv_path.name, exc)
            continue

        if set(REQUIRED_COLUMNS).issubset(set(header_cols)):
            matching_files.append(csv_path)

    if not matching_files:
        raise ValueError(
            f"No CSV file in '{directory}' contains all required columns: {REQUIRED_COLUMNS}"
        )

    for candidate in matching_files:
        if candidate.name.lower() == "train.csv":
            logger.info("Detected primary training dataset: %s", candidate)
            return candidate

    logger.info("Detected training dataset: %s", matching_files[0])
    return matching_files[0]


def load_raw_dataset(
    filepath: Optional[Path] = None,
    dataset_dir: Path = DATASET_DIR,
) -> pd.DataFrame:
    """
    Load the raw training dataset and validate path, non-emptiness, and columns.
    """
    target_path = Path(filepath) if filepath is not None else detect_training_csv(dataset_dir)

    if not target_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {target_path}")
    if not target_path.is_file():
        raise ValueError(f"Dataset path is not a file: {target_path}")
    if target_path.stat().st_size == 0:
        raise ValueError(f"Dataset file is empty: {target_path}")

    try:
        df = pd.read_csv(target_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset CSV contains no parseable data: {target_path}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to read CSV '{target_path}': {exc}") from exc

    # Normalize column names to guard against accidental leading/trailing spaces
    df.columns = df.columns.str.strip()

    if df.empty:
        raise ValueError(f"Loaded dataset has 0 rows: {target_path}")

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required columns {missing_columns} in '{target_path}'. "
            f"Found columns: {df.columns.tolist()}"
        )

    logger.info("Loaded raw dataset '%s' with shape %s", target_path.name, df.shape)
    return df


def load_test_dataset(dataset_dir: Path = DATASET_DIR) -> Optional[pd.DataFrame]:
    """Load test.csv if available for future-horizon verification."""
    test_path = Path(dataset_dir) / "test.csv"
    if not test_path.exists():
        logger.info("No test.csv found in %s", dataset_dir)
        return None
    df_test = pd.read_csv(test_path)
    df_test.columns = df_test.columns.str.strip()
    return df_test


if __name__ == "__main__":
    raw_df = load_raw_dataset()
    print(f"Dataset shape: {raw_df.shape}")
    print(f"Columns: {raw_df.columns.tolist()}")
    print(raw_df.head(5))
