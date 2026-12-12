"""Model evaluation, error analysis, and comparison chart generation."""

from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    CLEANED_DATA_PATH,
    EVALUATION_RESULTS_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    OUTPUTS_DIR,
    ensure_directories,
)
from src.eda import load_cleaned_dataset
from src.feature_engineering import FEATURE_COLUMNS, create_features
from src.train import chronological_split, compute_regression_metrics
from src.utils import get_logger, load_json, save_json

logger = get_logger(__name__)
sns.set_theme(style="whitegrid", context="notebook")


def load_evaluation_artifacts(
    model_path: Path = MODEL_PATH,
    results_path: Path = EVALUATION_RESULTS_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> tuple[Any, pd.DataFrame, dict[str, Any]]:
    """Load trained model, validation comparison CSV, and training metadata."""
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Run 'python -m src.train' first."
        )
    if not Path(results_path).exists():
        raise FileNotFoundError(
            f"Evaluation results CSV not found at {results_path}. Run 'python -m src.train' first."
        )

    model = joblib.load(model_path)
    results_df = pd.read_csv(results_path)
    metadata = load_json(metadata_path) if Path(metadata_path).exists() else {}
    return model, results_df, metadata


def generate_model_comparison_chart(
    results_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot RMSE, MAE, R², and training time across all trained models."""
    ordered = results_df.sort_values("RMSE", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    fig.suptitle("Machine Learning Model Comparison (Validation Period)", fontsize=14, fontweight="bold")

    # 1. RMSE & MAE comparison
    x = np.arange(len(ordered))
    width = 0.36
    axes[0].bar(x - width / 2, ordered["RMSE"], width, label="RMSE", color="#1F77B4")
    axes[0].bar(x + width / 2, ordered["MAE"], width, label="MAE", color="#FF7F0E")
    axes[0].set_title("Prediction Error (Lower is Better)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ordered["Model"], rotation=20, ha="right")
    axes[0].set_ylabel("Units")
    axes[0].legend()
    for idx, row in ordered.iterrows():
        axes[0].text(idx - width / 2, row["RMSE"] + 0.1, f"{row['RMSE']:.2f}", ha="center", fontsize=8)
        axes[0].text(idx + width / 2, row["MAE"] + 0.1, f"{row['MAE']:.2f}", ha="center", fontsize=8)
    axes[0].set_ylim(0, ordered["RMSE"].max() * 1.18)

    # 2. R² comparison
    sns.barplot(data=ordered, x="Model", y="R2", palette="viridis", hue="Model", legend=False, ax=axes[1])
    axes[1].set_title("R² Score (Higher is Better)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("R² Score")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].set_ylim(max(0.0, ordered["R2"].min() - 0.03), 1.0)
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height():.4f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                         ha="center", va="bottom", fontsize=8)

    # 3. Training Time comparison
    sns.barplot(data=ordered, x="Model", y="Training Time (s)", palette="magma", hue="Model", legend=False, ax=axes[2])
    axes[2].set_title("Training Duration")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("Seconds")
    axes[2].tick_params(axis="x", rotation=20)
    for p in axes[2].patches:
        axes[2].annotate(f"{p.get_height():.1f}s", (p.get_x() + p.get_width() / 2, p.get_height()),
                         ha="center", va="bottom", fontsize=8)
    axes[2].set_ylim(0, ordered["Training Time (s)"].max() * 1.18)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_actual_vs_predicted_chart(
    test_eval_df: pd.DataFrame,
    model_name: str,
    test_metrics: dict[str, float],
    output_path: Path,
) -> Path:
    """Plot scatter of actual vs predicted and daily aggregated test trend."""
    sample_df = (
        test_eval_df.sample(n=min(10000, len(test_eval_df)), random_state=42)
        if len(test_eval_df) > 10000
        else test_eval_df
    )
    daily_df = (
        test_eval_df.groupby("date", as_index=False)[["sales", "predicted_sales"]]
        .sum()
        .sort_values("date")
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    fig.suptitle(f"Actual vs. Predicted Sales — {model_name} (Untouched Test Set)", fontsize=14, fontweight="bold")

    # Left: Scatter plot
    axes[0].scatter(sample_df["sales"], sample_df["predicted_sales"], alpha=0.25, s=12, color="#2E86AB", label="Test Samples")
    max_val = max(sample_df["sales"].max(), sample_df["predicted_sales"].max())
    axes[0].plot([0, max_val], [0, max_val], color="#D62728", linestyle="--", linewidth=1.8, label="Ideal Fit (y = x)")
    axes[0].set_title(f"Record-Level Fit (R² = {test_metrics['r2']:.4f}, RMSE = {test_metrics['rmse']:.2f})")
    axes[0].set_xlabel("Actual Sales (Units)")
    axes[0].set_ylabel("Predicted Sales (Units)")
    axes[0].legend()

    # Right: Daily aggregate actual vs predicted
    axes[1].plot(daily_df["date"], daily_df["sales"], color="#1F77B4", linewidth=1.8, label="Actual Total Daily Sales")
    axes[1].plot(daily_df["date"], daily_df["predicted_sales"], color="#FF7F0E", linestyle="--", linewidth=1.6, label="Predicted Total Daily Sales")
    axes[1].set_title("Daily Total Sales Tracking Over Test Period")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Total Units Sold Across All Stores & Items")
    axes[1].legend()

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_residual_analysis_chart(
    test_eval_df: pd.DataFrame,
    model_name: str,
    output_path: Path,
) -> Path:
    """Plot residual distribution and residuals vs predicted values."""
    sample_df = (
        test_eval_df.sample(n=min(12000, len(test_eval_df)), random_state=42)
        if len(test_eval_df) > 12000
        else test_eval_df
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    fig.suptitle(f"Residual & Prediction Error Analysis — {model_name}", fontsize=14, fontweight="bold")

    # Left: Residual histogram
    sns.histplot(test_eval_df["residual"], bins=50, kde=True, color="#55A868", ax=axes[0])
    axes[0].axvline(0.0, color="#D62728", linestyle="--", linewidth=1.5, label="Zero Error")
    axes[0].set_title("Residual Distribution (Actual - Predicted)")
    axes[0].set_xlabel("Residual Error (Units)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    # Right: Residuals vs Predicted
    axes[1].scatter(sample_df["predicted_sales"], sample_df["residual"], alpha=0.22, s=12, color="#8172B3")
    axes[1].axhline(0.0, color="#D62728", linestyle="--", linewidth=1.5, label="Zero Error Line")
    axes[1].set_title("Residuals vs. Predicted Sales")
    axes[1].set_xlabel("Predicted Sales (Units)")
    axes[1].set_ylabel("Residual Error (Units)")
    axes[1].legend()

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_evaluation(
    cleaned_path: Path = CLEANED_DATA_PATH,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Evaluate the saved best model on the untouched test split and generate charts."""
    ensure_directories()
    model, results_df, metadata = load_evaluation_artifacts()
    model_name = metadata.get("model_name", str(results_df.sort_values("RMSE").iloc[0]["Model"]))

    cleaned_df = load_cleaned_dataset(cleaned_path)
    featured_df = create_features(cleaned_df, drop_na_lags=True)
    _, _, test_df = chronological_split(featured_df)

    test_eval_df = test_df[["date", "store", "item", "sales"]].copy()
    test_eval_df["predicted_sales"] = np.clip(
        model.predict(test_df[FEATURE_COLUMNS]), a_min=0.0, a_max=None
    )
    test_eval_df["residual"] = test_eval_df["sales"] - test_eval_df["predicted_sales"]
    test_eval_df["abs_error"] = test_eval_df["residual"].abs()

    test_metrics = compute_regression_metrics(
        test_eval_df["sales"], test_eval_df["predicted_sales"]
    )
    test_metrics_rounded = {k: round(v, 4) for k, v in test_metrics.items()}

    residual_stats = {
        "mean_residual": round(float(test_eval_df["residual"].mean()), 4),
        "std_residual": round(float(test_eval_df["residual"].std()), 4),
        "median_abs_error": round(float(test_eval_df["abs_error"].median()), 4),
        "p90_abs_error": round(float(test_eval_df["abs_error"].quantile(0.90)), 4),
        "p95_abs_error": round(float(test_eval_df["abs_error"].quantile(0.95)), 4),
        "max_abs_error": round(float(test_eval_df["abs_error"].max()), 4),
    }

    out_dir = Path(outputs_dir)
    comp_chart = generate_model_comparison_chart(results_df, out_dir / "model_comparison.png")
    avp_chart = generate_actual_vs_predicted_chart(
        test_eval_df, model_name, test_metrics_rounded, out_dir / "actual_vs_predicted.png"
    )
    res_chart = generate_residual_analysis_chart(
        test_eval_df, model_name, out_dir / "residual_analysis.png"
    )

    eval_summary = {
        "best_model": model_name,
        "test_rows": int(len(test_eval_df)),
        "test_date_start": test_eval_df["date"].min().strftime("%Y-%m-%d"),
        "test_date_end": test_eval_df["date"].max().strftime("%Y-%m-%d"),
        "test_metrics": test_metrics_rounded,
        "residual_analysis": residual_stats,
        "validation_comparison": results_df.to_dict(orient="records"),
        "charts": [str(comp_chart), str(avp_chart), str(res_chart)],
    }
    save_json(eval_summary, out_dir / "test_evaluation_summary.json")
    logger.info("Saved evaluation charts and summary to %s", out_dir)
    return eval_summary


if __name__ == "__main__":
    summary = run_evaluation()
    print("\n=== MODEL COMPARISON (VALIDATION) ===")
    print(pd.DataFrame(summary["validation_comparison"]).to_string(index=False))
    print(f"\n=== UNTOUCHED TEST EVALUATION ({summary['best_model']}) ===")
    print(f"Test Period: {summary['test_date_start']} to {summary['test_date_end']} ({summary['test_rows']:,} rows)")
    print("Test Metrics:", summary["test_metrics"])
    print("Residual Stats:", summary["residual_analysis"])
    print("Charts Saved:", summary["charts"])
