"""Chronological data splitting, multi-model training, and best-model selection."""

from datetime import datetime, timezone
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    CLEANED_DATA_PATH,
    EVALUATION_RESULTS_PATH,
    FEATURE_COLUMNS_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    TEST_START_DATE,
    TRAIN_END_DATE,
    VALIDATION_END_DATE,
    VALIDATION_START_DATE,
    ensure_directories,
)
from src.eda import load_cleaned_dataset
from src.feature_engineering import FEATURE_COLUMNS, create_features
from src.utils import get_logger, save_json

logger = get_logger(__name__)


def chronological_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split engineered time-series data into chronological train, validation, and test sets.

    - Train: <= 2016-12-31
    - Validation: 2017-01-01 to 2017-06-30 (used for model selection)
    - Test: >= 2017-07-01 (held out untouched until final evaluation)
    """
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])

    train_df = data[data["date"] <= pd.Timestamp(TRAIN_END_DATE)].copy()
    val_df = data[
        (data["date"] >= pd.Timestamp(VALIDATION_START_DATE))
        & (data["date"] <= pd.Timestamp(VALIDATION_END_DATE))
    ].copy()
    test_df = data[data["date"] >= pd.Timestamp(TEST_START_DATE)].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Chronological split produced an empty partition: "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

    return train_df, val_df, test_df


def get_candidate_models() -> dict[str, Any]:
    """
    Return the candidate regression models with computationally balanced hyperparameters.

    Note: RandomForest uses max_samples=150000 and GradientBoosting uses subsample=0.25
    so training across ~716k rows runs efficiently on standard laptop hardware without
    compromising generalization.
    """
    return {
        "Linear Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=12,
            min_samples_leaf=20,
            random_state=42,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=80,
            max_depth=14,
            min_samples_leaf=10,
            max_samples=150000,
            n_jobs=-1,
            random_state=42,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.08,
            max_depth=4,
            subsample=0.25,
            random_state=42,
        ),
    }


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R² regression metrics."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}


def train_and_select_models() -> dict[str, Any]:
    """
    Train all candidate models, compare validation metrics, evaluate the winner on test,
    and persist the best model, metadata, feature columns, and evaluation table.
    """
    ensure_directories()
    cleaned_df = load_cleaned_dataset(CLEANED_DATA_PATH)
    featured_df = create_features(cleaned_df, drop_na_lags=True)

    train_df, val_df, test_df = chronological_split(featured_df)
    logger.info(
        "Chronological split sizes -> Train: %d | Validation: %d | Test: %d",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["sales"]
    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df["sales"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["sales"]

    models = get_candidate_models()
    results_rows: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}

    for model_name, estimator in models.items():
        logger.info("Training %s...", model_name)
        start_time = time.perf_counter()
        try:
            estimator.fit(X_train, y_train)
            elapsed = time.perf_counter() - start_time
            val_preds = np.clip(estimator.predict(X_val), a_min=0.0, a_max=None)
            metrics = compute_regression_metrics(y_val, val_preds)

            results_rows.append(
                {
                    "Model": model_name,
                    "MAE": round(metrics["mae"], 4),
                    "MSE": round(metrics["mse"], 4),
                    "RMSE": round(metrics["rmse"], 4),
                    "R2": round(metrics["r2"], 4),
                    "Training Time (s)": round(elapsed, 2),
                }
            )
            trained_models[model_name] = estimator
            logger.info(
                "%s -> Val RMSE: %.4f | MAE: %.4f | R2: %.4f | Time: %.2fs",
                model_name,
                metrics["rmse"],
                metrics["mae"],
                metrics["r2"],
                elapsed,
            )
        except Exception as exc:
            logger.error("Failed to train %s: %s", model_name, exc)
            raise

    results_df = pd.DataFrame(results_rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
    best_model_name = str(results_df.iloc[0]["Model"])
    best_estimator = trained_models[best_model_name]
    logger.info("Selected best model based on lowest Validation RMSE: %s", best_model_name)

    # Evaluate the selected best model ONCE on the untouched test period
    test_preds = np.clip(best_estimator.predict(X_test), a_min=0.0, a_max=None)
    test_metrics = compute_regression_metrics(y_test, test_preds)
    test_metrics_rounded = {k: round(v, 4) for k, v in test_metrics.items()}
    logger.info(
        "Untouched Test Performance (%s) -> RMSE: %.4f | MAE: %.4f | R2: %.4f",
        best_model_name,
        test_metrics["rmse"],
        test_metrics["mae"],
        test_metrics["r2"],
    )

    # Persist evaluation comparison table, model artifact, feature columns, and metadata
    EVALUATION_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(EVALUATION_RESULTS_PATH, index=False)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_estimator, MODEL_PATH)

    save_json({"feature_columns": FEATURE_COLUMNS}, FEATURE_COLUMNS_PATH)

    best_val_row = results_df.iloc[0].to_dict()
    metadata: dict[str, Any] = {
        "model_name": best_model_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "feature_count": len(FEATURE_COLUMNS),
        "training_period": {
            "start": train_df["date"].min().strftime("%Y-%m-%d"),
            "end": train_df["date"].max().strftime("%Y-%m-%d"),
            "rows": int(len(train_df)),
        },
        "validation_period": {
            "start": val_df["date"].min().strftime("%Y-%m-%d"),
            "end": val_df["date"].max().strftime("%Y-%m-%d"),
            "rows": int(len(val_df)),
        },
        "test_period": {
            "start": test_df["date"].min().strftime("%Y-%m-%d"),
            "end": test_df["date"].max().strftime("%Y-%m-%d"),
            "rows": int(len(test_df)),
        },
        "validation_metrics": {
            "mae": float(best_val_row["MAE"]),
            "mse": float(best_val_row["MSE"]),
            "rmse": float(best_val_row["RMSE"]),
            "r2": float(best_val_row["R2"]),
        },
        "test_metrics": test_metrics_rounded,
        "all_validation_results": results_rows,
        "model_parameters": {
            k: str(v) for k, v in best_estimator.get_params().items()
        },
    }
    save_json(metadata, MODEL_METADATA_PATH)

    return {
        "results_df": results_df,
        "best_model_name": best_model_name,
        "test_metrics": test_metrics_rounded,
        "metadata": metadata,
    }


if __name__ == "__main__":
    summary = train_and_select_models()
    print("\n=== VALIDATION MODEL COMPARISON TABLE ===")
    print(summary["results_df"].to_string(index=False))
    print(f"\nBest Model Selected: {summary['best_model_name']}")
    print(f"Untouched Test Metrics: {summary['test_metrics']}")
