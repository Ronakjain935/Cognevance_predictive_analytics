"""Iterative multi-step future sales forecasting without future data leakage."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import CLEANED_DATA_PATH
from src.predict import (
    get_cached_model_bundle,
    get_store_item_history,
    predict_from_history,
)
from src.utils import get_logger

logger = get_logger(__name__)

MAX_FORECAST_HORIZON = 365
MIN_RECOMMENDED_HISTORY_DAYS = 28


def generate_forecast(
    store_id: int,
    item_id: int,
    start_date: Any,
    horizon_days: int = 30,
    cleaned_path: Path = CLEANED_DATA_PATH,
) -> dict[str, Any]:
    """
    Generate daily recursive multi-step forecasts for a store-item combination.

    At each forecast step:
    1. Build calendar, lag, rolling, and EWMA features strictly from past
       observations and prior model predictions.
    2. Predict daily sales using the shared trained model.
    3. Append the predicted sales to the rolling history buffer for step t + 1.
    """
    if not isinstance(horizon_days, int) or isinstance(horizon_days, bool):
        raise ValueError("horizon_days must be an integer.")
    if horizon_days < 1 or horizon_days > MAX_FORECAST_HORIZON:
        raise ValueError(
            f"horizon_days must be between 1 and {MAX_FORECAST_HORIZON}; got {horizon_days}."
        )

    try:
        start_ts = pd.Timestamp(start_date).normalize()
    except Exception as exc:
        raise ValueError(f"Invalid start_date '{start_date}': {exc}") from exc

    if pd.isna(start_ts):
        raise ValueError(f"Invalid start_date '{start_date}'.")

    model, metadata, feature_cols = get_cached_model_bundle()
    model_name = str(metadata.get("model_name", "Random Forest Regressor"))

    series_df = get_store_item_history(
        store_id=store_id,
        item_id=item_id,
        before_date=start_ts,
        cleaned_path=cleaned_path,
    )

    history_count = int(len(series_df))
    warning_msg: str | None = None
    if history_count < MIN_RECOMMENDED_HISTORY_DAYS:
        warning_msg = (
            f"Only {history_count} historical days found before {start_ts.strftime('%Y-%m-%d')} "
            f"(recommended >= {MIN_RECOMMENDED_HISTORY_DAYS} days). Missing early lags were padded "
            "using the store-item historical mean."
        )
        logger.warning(warning_msg)

    last_hist_date = series_df["date"].max().normalize()
    history_buffer = series_df["sales"].astype(float).tail(90).tolist()

    # If start_date is further ahead than last_hist_date + 1 day, step forward recursively first
    bridge_date = last_hist_date + pd.Timedelta(days=1)
    while bridge_date < start_ts:
        bridge_pred = predict_from_history(
            model=model,
            feature_columns=feature_cols,
            target_date=bridge_date,
            store_id=store_id,
            item_id=item_id,
            history_sales=history_buffer,
        )
        history_buffer.append(bridge_pred)
        bridge_date += pd.Timedelta(days=1)

    daily_forecasts: list[dict[str, Any]] = []
    for step in range(horizon_days):
        forecast_date = start_ts + pd.Timedelta(days=step)
        pred_value = predict_from_history(
            model=model,
            feature_columns=feature_cols,
            target_date=forecast_date,
            store_id=store_id,
            item_id=item_id,
            history_sales=history_buffer,
        )
        history_buffer.append(pred_value)
        daily_forecasts.append(
            {
                "date": forecast_date.strftime("%Y-%m-%d"),
                "predicted_sales": round(float(pred_value), 2),
            }
        )

    total_sales = round(sum(item["predicted_sales"] for item in daily_forecasts), 2)
    avg_sales = round(total_sales / len(daily_forecasts), 2)
    end_ts = start_ts + pd.Timedelta(days=horizon_days - 1)

    return {
        "store_id": int(store_id),
        "item_id": int(item_id),
        "start_date": start_ts.strftime("%Y-%m-%d"),
        "end_date": end_ts.strftime("%Y-%m-%d"),
        "horizon_days": int(horizon_days),
        "model_name": model_name,
        "history_points_used": history_count,
        "warning": warning_msg,
        "total_forecast_sales": total_sales,
        "average_daily_forecast": avg_sales,
        "forecasts": daily_forecasts,
        "disclaimer": (
            "Forecast values are statistical estimates derived from historical demand "
            "patterns and recursive predictions, not guaranteed future sales."
        ),
    }


def forecast_to_dataframe(forecast_result: dict[str, Any]) -> pd.DataFrame:
    """Convert forecast output dictionary into a tidy tabular DataFrame."""
    df = pd.DataFrame(forecast_result["forecasts"])
    df.insert(0, "item_id", forecast_result["item_id"])
    df.insert(0, "store_id", forecast_result["store_id"])
    return df


if __name__ == "__main__":
    result = generate_forecast(
        store_id=1,
        item_id=1,
        start_date="2018-01-01",
        horizon_days=14,
    )
    print(f"\n=== 14-DAY FORECAST (Store {result['store_id']}, Item {result['item_id']}) ===")
    print(f"Model: {result['model_name']} | History days used: {result['history_points_used']}")
    print(f"Total Forecast: {result['total_forecast_sales']} units | Daily Avg: {result['average_daily_forecast']}")
    print(forecast_to_dataframe(result).to_string(index=False))
    print("\nDisclaimer:", result["disclaimer"])
