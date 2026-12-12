"""Time-series feature engineering without data leakage."""

from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.config import CLEANED_DATA_PATH, LAG_WINDOWS, ROLLING_WINDOWS
from src.eda import load_cleaned_dataset
from src.utils import get_logger

logger = get_logger(__name__)

DATE_FEATURES: list[str] = [
    "year",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "quarter",
    "is_weekend",
]

ENTITY_FEATURES: list[str] = [
    "store",
    "item",
]

LAG_FEATURES: list[str] = [f"lag_{w}" for w in LAG_WINDOWS]

ROLLING_FEATURES: list[str] = (
    [f"rolling_mean_{w}" for w in ROLLING_WINDOWS]
    + [f"rolling_std_{w}" for w in ROLLING_WINDOWS]
)

ADVANCED_FEATURES: list[str] = [
    "ewm_mean_7",
    "prev_week_avg",
    "prev_month_avg",
]

FEATURE_COLUMNS: list[str] = (
    ENTITY_FEATURES
    + DATE_FEATURES
    + LAG_FEATURES
    + ROLLING_FEATURES
    + ADVANCED_FEATURES
)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "store": "Unique store identifier (1-10) capturing store-level baseline volume.",
    "item": "Unique item identifier (1-50) capturing product-level demand volume.",
    "year": "Calendar year capturing multi-year retail growth trend.",
    "month": "Month of year (1-12) capturing annual seasonality (e.g., summer peak).",
    "day": "Day of month (1-31) capturing intra-month billing/payday cycles.",
    "day_of_week": "Day of week (0=Monday to 6=Sunday) capturing weekly shopping rhythm.",
    "day_of_year": "Day index within the year (1-366) for smooth seasonal positioning.",
    "quarter": "Calendar quarter (1-4) summarizing quarterly retail cycles.",
    "is_weekend": "Binary indicator (1 for Saturday/Sunday, 0 otherwise) for weekend surges.",
    "lag_1": "Actual/forecasted sales 1 day prior (short-term momentum).",
    "lag_7": "Sales 7 days prior (same weekday last week).",
    "lag_14": "Sales 14 days prior (same weekday two weeks ago).",
    "lag_28": "Sales 28 days prior (same weekday four weeks ago).",
    "rolling_mean_7": "Mean sales over the previous 7 days (shifted by 1 day to avoid leakage).",
    "rolling_mean_14": "Mean sales over the previous 14 days (shifted by 1 day).",
    "rolling_mean_28": "Mean sales over the previous 28 days (shifted by 1 day).",
    "rolling_std_7": "Sales volatility (std dev) over the previous 7 days (shifted by 1 day).",
    "rolling_std_14": "Sales volatility (std dev) over the previous 14 days (shifted by 1 day).",
    "rolling_std_28": "Sales volatility (std dev) over the previous 28 days (shifted by 1 day).",
    "ewm_mean_7": "7-day exponentially weighted moving average of past sales (weights recent days higher).",
    "prev_week_avg": "Average sales from days t-14 to t-8 (prior week benchmark).",
    "prev_month_avg": "Average sales over the preceding 30 days (shifted by 1 day, min 28 days).",
}


def get_feature_columns() -> list[str]:
    """Return an ordered copy of the model input feature column names."""
    return list(FEATURE_COLUMNS)


def extract_date_features(dates: pd.Series) -> pd.DataFrame:
    """Extract leakage-free calendar features from a datetime Series."""
    dt = pd.to_datetime(dates)
    return pd.DataFrame(
        {
            "year": dt.dt.year.astype("int32"),
            "month": dt.dt.month.astype("int32"),
            "day": dt.dt.day.astype("int32"),
            "day_of_week": dt.dt.dayofweek.astype("int32"),
            "day_of_year": dt.dt.dayofyear.astype("int32"),
            "quarter": dt.dt.quarter.astype("int32"),
            "is_weekend": (dt.dt.dayofweek >= 5).astype("int32"),
        },
        index=dates.index,
    )


def handle_missing_lag_features(
    df: pd.DataFrame,
    drop_na_lags: bool = True,
) -> pd.DataFrame:
    """
    Handle NaN values introduced by lag and rolling windows.

    - When drop_na_lags=True (default for training), drops initial warm-up rows
      where full lag/rolling history is unavailable so models train only on real history.
    - When drop_na_lags=False, forward/back-fills within each (store, item) series
      and fills any remaining missing values with 0.0.
    """
    lag_and_roll_cols = LAG_FEATURES + ROLLING_FEATURES + ADVANCED_FEATURES
    if drop_na_lags:
        before = len(df)
        cleaned = df.dropna(subset=lag_and_roll_cols).reset_index(drop=True)
        logger.info(
            "Dropped %d warm-up rows with incomplete lag history; %d rows remain.",
            before - len(cleaned),
            len(cleaned),
        )
        return cleaned

    filled = df.copy()
    filled = filled.sort_values(["store", "item", "date"]).reset_index(drop=True)
    filled[lag_and_roll_cols] = (
        filled.groupby(["store", "item"], sort=False)[lag_and_roll_cols]
        .bfill()
        .fillna(0.0)
    )
    return filled


def create_features(
    df: pd.DataFrame,
    drop_na_lags: bool = True,
) -> pd.DataFrame:
    """
    Generate calendar, lag, rolling, and EWMA features per (store, item) without data leakage.

    All historical features use strictly shifted past sales (<= t - 1).
    """
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty; cannot engineer features.")

    required = {"date", "store", "item", "sales"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for feature engineering: {sorted(missing)}")

    # Sort chronologically within each (store, item) series before computing lags
    featured = df.copy()
    featured["date"] = pd.to_datetime(featured["date"])
    featured = featured.sort_values(["store", "item", "date"]).reset_index(drop=True)

    # 1. Calendar features
    date_feats = extract_date_features(featured["date"])
    for col in date_feats.columns:
        featured[col] = date_feats[col]

    # 2. Lag features per store-item combination
    grouped_sales = featured.groupby(["store", "item"], sort=False)["sales"]
    for lag in LAG_WINDOWS:
        featured[f"lag_{lag}"] = grouped_sales.shift(lag).astype("float32")

    # 3. Shifted sales series (strictly <= t - 1) for leakage-free rolling & EWMA stats
    featured["_shifted_sales"] = grouped_sales.shift(1)
    grouped_shifted = featured.groupby(["store", "item"], sort=False)["_shifted_sales"]

    for window in ROLLING_WINDOWS:
        featured[f"rolling_mean_{window}"] = (
            grouped_shifted.rolling(window=window, min_periods=window)
            .mean()
            .reset_index(level=[0, 1], drop=True)
            .astype("float32")
        )
        featured[f"rolling_std_{window}"] = (
            grouped_shifted.rolling(window=window, min_periods=window)
            .std(ddof=1)
            .reset_index(level=[0, 1], drop=True)
            .astype("float32")
        )

    # 4. Advanced temporal statistics (strictly past-only)
    featured["ewm_mean_7"] = (
        grouped_shifted.transform(lambda s: s.ewm(span=7, adjust=False).mean())
        .astype("float32")
    )
    featured["prev_week_avg"] = (
        grouped_sales.shift(8)
        .groupby([featured["store"], featured["item"]], sort=False)
        .rolling(window=7, min_periods=7)
        .mean()
        .reset_index(level=[0, 1], drop=True)
        .astype("float32")
    )
    featured["prev_month_avg"] = (
        grouped_shifted.rolling(window=30, min_periods=28)
        .mean()
        .reset_index(level=[0, 1], drop=True)
        .astype("float32")
    )

    featured = featured.drop(columns=["_shifted_sales"])

    # 5. Handle warm-up NaNs and restore global chronological ordering
    featured = handle_missing_lag_features(featured, drop_na_lags=drop_na_lags)
    featured = featured.sort_values(["date", "store", "item"]).reset_index(drop=True)
    return featured


def build_single_row_features(
    target_date: Any,
    store_id: int,
    item_id: int,
    history_sales: Sequence[float],
) -> pd.DataFrame:
    """
    Build a single-row feature DataFrame matching FEATURE_COLUMNS for online inference.

    Parameters
    ----------
    target_date : date-like
        Date to predict.
    store_id : int
        Store identifier.
    item_id : int
        Item identifier.
    history_sales : Sequence[float]
        Chronological daily sales values strictly BEFORE target_date
        (last element corresponds to target_date - 1 day).
    """
    if len(history_sales) == 0:
        raise ValueError(
            "history_sales must contain at least 1 historical observation."
        )

    dt = pd.Timestamp(target_date)
    hist = np.asarray(history_sales, dtype=np.float64)

    # Pad on the left with series mean only if fewer than 28 historical days exist
    if len(hist) < 28:
        pad_value = float(np.mean(hist))
        pad_len = 28 - len(hist)
        padded = np.concatenate([np.full(pad_len, pad_value, dtype=np.float64), hist])
    else:
        padded = hist

    hist_series = pd.Series(padded, dtype="float64")
    recent_30 = padded[-30:] if len(padded) >= 30 else padded

    row: dict[str, Any] = {
        "store": int(store_id),
        "item": int(item_id),
        "year": int(dt.year),
        "month": int(dt.month),
        "day": int(dt.day),
        "day_of_week": int(dt.dayofweek),
        "day_of_year": int(dt.dayofyear),
        "quarter": int(dt.quarter),
        "is_weekend": int(dt.dayofweek >= 5),
        "lag_1": float(padded[-1]),
        "lag_7": float(padded[-7]),
        "lag_14": float(padded[-14]),
        "lag_28": float(padded[-28]),
        "rolling_mean_7": float(np.mean(padded[-7:])),
        "rolling_mean_14": float(np.mean(padded[-14:])),
        "rolling_mean_28": float(np.mean(padded[-28:])),
        "rolling_std_7": float(np.std(padded[-7:], ddof=1)),
        "rolling_std_14": float(np.std(padded[-14:], ddof=1)),
        "rolling_std_28": float(np.std(padded[-28:], ddof=1)),
        "ewm_mean_7": float(hist_series.ewm(span=7, adjust=False).mean().iloc[-1]),
        "prev_week_avg": float(np.mean(padded[-14:-7])),
        "prev_month_avg": float(np.mean(recent_30)),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


if __name__ == "__main__":
    cleaned_df = load_cleaned_dataset(CLEANED_DATA_PATH)
    featured_df = create_features(cleaned_df, drop_na_lags=True)
    print(f"Engineered dataset shape: {featured_df.shape}")
    print(f"Feature count: {len(FEATURE_COLUMNS)}")
    print("Features:", FEATURE_COLUMNS)
    print("\nSample engineered rows:")
    print(featured_df[["date", "store", "item", "sales", "lag_1", "lag_7", "rolling_mean_7", "ewm_mean_7"]].head(5))
