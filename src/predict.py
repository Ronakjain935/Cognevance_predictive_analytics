"""Reusable model loading, validation, and single-day sales prediction module."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CLEANED_DATA_PATH,
    FEATURE_COLUMNS_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    TRAIN_END_DATE,
)
from src.feature_engineering import FEATURE_COLUMNS, build_single_row_features
from src.utils import get_logger, load_json

logger = get_logger(__name__)


def load_model(model_path: Path = MODEL_PATH) -> Any:
    """Load the serialized Joblib model with missing and corruption checks."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{path}'. Run 'python -m src.train' first."
        )
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Model file is invalid or empty: '{path}'")

    try:
        model = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load corrupted model file '{path}': {exc}") from exc

    if not hasattr(model, "predict"):
        raise TypeError(f"Loaded artifact from '{path}' does not implement '.predict()'.")

    # Single-row online predictions run much faster sequentially without worker pool overhead
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1

    return model


def load_model_metadata(metadata_path: Path = MODEL_METADATA_PATH) -> dict[str, Any]:
    """Load model training and evaluation metadata JSON."""
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model metadata file not found at '{path}'. Run 'python -m src.train' first."
        )
    try:
        data = load_json(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to parse model metadata '{path}': {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Invalid metadata format in '{path}'; expected JSON object.")
    return data


def load_feature_columns(feature_columns_path: Path = FEATURE_COLUMNS_PATH) -> list[str]:
    """Load the ordered list of feature column names expected by the trained model."""
    path = Path(feature_columns_path)
    if not path.exists():
        logger.warning("Feature columns file not found at '%s'; using default FEATURE_COLUMNS.", path)
        return list(FEATURE_COLUMNS)

    data = load_json(path)
    cols = data.get("feature_columns") if isinstance(data, dict) else data
    if not isinstance(cols, list) or not cols:
        raise ValueError(f"Invalid feature columns schema in '{path}'.")
    return [str(c) for c in cols]


def _is_cross_version_pickle_error(exc: Exception) -> bool:
    """Detect scikit-learn / Cython binary incompatibility errors across environments."""
    msg = str(exc).lower()
    markers = (
        "cinit()",
        "incompatible dtype",
        "node array",
        "stack_global",
        "unsupported pickle protocol",
        "positional arguments",
    )
    return any(marker in msg for marker in markers)


def _rebuild_compatible_model(feature_cols: list[str]) -> Any:
    """
    Rebuild a compatible RandomForestRegressor in the active Python/scikit-learn runtime
    when a pre-saved joblib binary cannot be unpickled across scikit-learn versions.
    """
    from sklearn.ensemble import RandomForestRegressor

    from src.feature_engineering import create_features

    logger.warning(
        "Rebuilding RandomForestRegressor for the current Python/scikit-learn environment..."
    )
    history_df = _load_cached_history_df(str(Path(CLEANED_DATA_PATH).resolve()))
    featured_df = create_features(history_df, drop_na_lags=True)
    train_df = featured_df[featured_df["date"] <= pd.Timestamp(TRAIN_END_DATE)]

    model = RandomForestRegressor(
        n_estimators=30,
        max_depth=12,
        min_samples_leaf=10,
        max_samples=50000,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(train_df[feature_cols], train_df["sales"])
    model.n_jobs = 1

    try:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH, compress=3)
        logger.info("Cached rebuilt compatible model to %s", MODEL_PATH)
    except Exception as exc:
        logger.warning("Could not persist rebuilt model to disk (using in-memory copy): %s", exc)

    return model


@lru_cache(maxsize=1)
def get_cached_model_bundle() -> tuple[Any, dict[str, Any], list[str]]:
    """Cache loaded model, metadata, and feature list in memory for API/UI reuse."""
    metadata = load_model_metadata(MODEL_METADATA_PATH)
    feature_cols = load_feature_columns(FEATURE_COLUMNS_PATH)
    try:
        model = load_model(MODEL_PATH)
    except (FileNotFoundError, RuntimeError, ValueError, TypeError) as exc:
        if isinstance(exc, FileNotFoundError) or _is_cross_version_pickle_error(exc):
            logger.warning("Model load fallback triggered: %s", exc)
            model = _rebuild_compatible_model(feature_cols)
        else:
            raise
    return model, metadata, feature_cols


@lru_cache(maxsize=1)
def _load_cached_history_df(cleaned_path_str: str) -> pd.DataFrame:
    """Load and cache cleaned historical sales data indexed for fast series lookup."""
    path = Path(cleaned_path_str)
    gz_path = Path(f"{path}.gz")
    if path.exists():
        target = path
    elif gz_path.exists():
        target = gz_path
    else:
        raise FileNotFoundError(
            f"Cleaned historical dataset not found at '{path}'. Run 'python -m src.preprocessing' first."
        )
    df = pd.read_csv(target)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["store", "item", "date"]).reset_index(drop=True)


def get_store_item_history(
    store_id: int,
    item_id: int,
    before_date: Optional[Any] = None,
    cleaned_path: Path = CLEANED_DATA_PATH,
) -> pd.DataFrame:
    """
    Retrieve chronological sales history for a given (store_id, item_id).

    Raises ValueError if store_id or item_id is invalid or absent from history.
    """
    df = _load_cached_history_df(str(Path(cleaned_path).resolve()))
    valid_stores = set(df["store"].unique().tolist())
    valid_items = set(df["item"].unique().tolist())

    if int(store_id) not in valid_stores:
        raise ValueError(
            f"Invalid store_id={store_id}. Available stores: {sorted(valid_stores)}"
        )
    if int(item_id) not in valid_items:
        raise ValueError(
            f"Invalid item_id={item_id}. Available items range from {min(valid_items)} to {max(valid_items)}."
        )

    series_df = df[(df["store"] == int(store_id)) & (df["item"] == int(item_id))].copy()
    if before_date is not None:
        cutoff = pd.Timestamp(before_date).normalize()
        series_df = series_df[series_df["date"] < cutoff].copy()

    if series_df.empty:
        raise ValueError(
            f"No historical sales data available before {before_date} for store={store_id}, item={item_id}."
        )
    return series_df.sort_values("date").reset_index(drop=True)


def predict_from_history(
    model: Any,
    feature_columns: list[str],
    target_date: Any,
    store_id: int,
    item_id: int,
    history_sales: Sequence[float],
) -> float:
    """Generate a single non-negative sales prediction from historical sales values."""
    features_df = build_single_row_features(
        target_date=target_date,
        store_id=store_id,
        item_id=item_id,
        history_sales=history_sales,
    )
    features_df = features_df[feature_columns]
    raw_pred = float(model.predict(features_df)[0])
    return float(np.clip(raw_pred, a_min=0.0, a_max=None))


def predict_single_day(
    store_id: int,
    item_id: int,
    prediction_date: Any,
    history_sales: Optional[Sequence[float]] = None,
    cleaned_path: Path = CLEANED_DATA_PATH,
) -> dict[str, Any]:
    """
    Predict sales for a single (store_id, item_id, prediction_date).

    Uses caller-supplied history_sales if provided; otherwise looks up stored
    historical sales before prediction_date (bridging any multi-day future gap
    recursively without using future actuals).
    """
    try:
        target_ts = pd.Timestamp(prediction_date).normalize()
    except Exception as exc:
        raise ValueError(f"Invalid prediction_date '{prediction_date}': {exc}") from exc

    if pd.isna(target_ts):
        raise ValueError(f"Invalid prediction_date '{prediction_date}'.")

    model, metadata, feature_cols = get_cached_model_bundle()
    model_name = str(metadata.get("model_name", "Best Regression Model"))

    if history_sales is not None:
        hist_list = [float(x) for x in history_sales]
        if not hist_list:
            raise ValueError("Provided history_sales cannot be empty.")
        if any(x < 0 or np.isnan(x) for x in hist_list):
            raise ValueError("All values in history_sales must be non-negative numbers.")
        pred_val = predict_from_history(
            model=model,
            feature_columns=feature_cols,
            target_date=target_ts,
            store_id=store_id,
            item_id=item_id,
            history_sales=hist_list,
        )
        history_source = "provided"
    else:
        series_df = get_store_item_history(
            store_id=store_id,
            item_id=item_id,
            before_date=target_ts,
            cleaned_path=cleaned_path,
        )
        last_hist_date = series_df["date"].max().normalize()
        # Keep the last 90 days for fast feature construction
        hist_buffer = series_df["sales"].astype(float).tail(90).tolist()
        gap_days = int((target_ts - last_hist_date).days)

        if gap_days <= 1:
            pred_val = predict_from_history(
                model=model,
                feature_columns=feature_cols,
                target_date=target_ts,
                store_id=store_id,
                item_id=item_id,
                history_sales=hist_buffer,
            )
            history_source = "stored_history"
        else:
            # Step forward recursively day-by-day using only past + predicted values
            current_date = last_hist_date + pd.Timedelta(days=1)
            pred_val = 0.0
            while current_date <= target_ts:
                pred_val = predict_from_history(
                    model=model,
                    feature_columns=feature_cols,
                    target_date=current_date,
                    store_id=store_id,
                    item_id=item_id,
                    history_sales=hist_buffer,
                )
                hist_buffer.append(pred_val)
                current_date += pd.Timedelta(days=1)
            history_source = "recursive_stored_history"

    return {
        "store_id": int(store_id),
        "item_id": int(item_id),
        "prediction_date": target_ts.strftime("%Y-%m-%d"),
        "predicted_sales": round(float(pred_val), 2),
        "model_name": model_name,
        "history_source": history_source,
        "note": "Predicted sales are statistical estimates, not guaranteed actual demand.",
    }


if __name__ == "__main__":
    sample_stored = predict_single_day(store_id=1, item_id=1, prediction_date="2018-01-01")
    print("Sample prediction using stored history:", sample_stored)

    sample_custom = predict_single_day(
        store_id=2,
        item_id=28,
        prediction_date="2018-01-05",
        history_sales=[95, 102, 110, 98, 105, 115, 120] * 4,
    )
    print("Sample prediction using custom history:", sample_custom)
