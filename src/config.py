"""Central configuration for paths, dataset schema, splits, and feature settings."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base project directory (cognevance_predictive_analytics/)
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present
load_dotenv(BASE_DIR / ".env")


def _resolve_path(env_key: str, default_relative: str) -> Path:
    """Resolve an environment path relative to BASE_DIR when not absolute."""
    raw_value = os.getenv(env_key, default_relative)
    candidate = Path(raw_value)
    return candidate if candidate.is_absolute() else (BASE_DIR / candidate)


# Core directories
DATASET_DIR: Path = _resolve_path("DATASET_DIR", "dataset")
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
MODELS_DIR: Path = BASE_DIR / "models"
DATABASE_DIR: Path = BASE_DIR / "database"
REPORTS_DIR: Path = BASE_DIR / "reports"
SCREENSHOTS_DIR: Path = BASE_DIR / "screenshots"

# Artifact file paths
CLEANED_DATA_PATH: Path = _resolve_path("CLEANED_DATA_PATH", "outputs/cleaned_data.csv")
EVALUATION_RESULTS_PATH: Path = _resolve_path(
    "EVALUATION_RESULTS_PATH", "outputs/evaluation_results.csv"
)
MODEL_PATH: Path = _resolve_path("MODEL_PATH", "models/best_model.joblib")
MODEL_METADATA_PATH: Path = _resolve_path(
    "MODEL_METADATA_PATH", "models/model_metadata.json"
)
FEATURE_COLUMNS_PATH: Path = _resolve_path(
    "FEATURE_COLUMNS_PATH", "models/feature_columns.json"
)
DATABASE_PATH: Path = _resolve_path("DATABASE_PATH", "database/prediction_history.db")

# Dataset schema requirements
REQUIRED_COLUMNS: list[str] = ["date", "store", "item", "sales"]

# Chronological split boundaries for time-series training, validation, and testing
TRAIN_END_DATE: str = "2016-12-31"
VALIDATION_START_DATE: str = "2017-01-01"
VALIDATION_END_DATE: str = "2017-06-30"
TEST_START_DATE: str = "2017-07-01"

# Time-series lag and rolling window configurations (in days)
LAG_WINDOWS: list[int] = [1, 7, 14, 28]
ROLLING_WINDOWS: list[int] = [7, 14, 28]

# API & Server configuration
API_BASE_URL: str = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
API_HOST: str = os.getenv("API_HOST", "127.0.0.1")
API_PORT: int = int(os.getenv("API_PORT", "8000"))


def ensure_directories() -> None:
    """Create all required project output, model, and database directories."""
    for directory in (
        DATASET_DIR,
        OUTPUTS_DIR,
        MODELS_DIR,
        DATABASE_DIR,
        REPORTS_DIR,
        SCREENSHOTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
