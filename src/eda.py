"""Exploratory Data Analysis (EDA): statistical summaries, business insights, and charts."""

from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import seaborn as sns

from src.config import CLEANED_DATA_PATH, OUTPUTS_DIR, ensure_directories
from src.preprocessing import run_preprocessing
from src.utils import get_logger, save_json

logger = get_logger(__name__)

sns.set_theme(style="whitegrid", context="notebook")

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]
WEEKDAY_ORDER = [
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
]


def load_cleaned_dataset(cleaned_path: Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load cleaned CSV (or compressed .csv.gz) data, or run preprocessing if missing."""
    path = Path(cleaned_path)
    gz_path = Path(f"{path}.gz")

    if path.exists():
        df = pd.read_csv(path)
    elif gz_path.exists():
        df = pd.read_csv(gz_path)
    else:
        logger.info("Cleaned dataset not found at %s. Running preprocessing first.", path)
        df, _ = run_preprocessing(output_path=path)
        return df

    df["date"] = pd.to_datetime(df["date"])
    return df


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive dataset, time-trend, store, item, and growth statistics."""
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data["year_month"] = data["date"].dt.to_period("M").astype(str)
    data["weekday"] = data["date"].dt.day_name()

    daily_totals = data.groupby("date", as_index=False)["sales"].sum()
    monthly_totals = data.groupby("year_month", as_index=False)["sales"].sum()
    yearly_totals = (
        data.groupby("year", as_index=False)["sales"]
        .agg(total_sales="sum", avg_record_sales="mean")
        .sort_values("year")
    )
    yearly_totals["yoy_growth_pct"] = yearly_totals["total_sales"].pct_change() * 100.0

    monthly_seasonality = (
        data.groupby("month", as_index=False)["sales"]
        .agg(total_sales="sum", avg_sales="mean")
        .sort_values("month")
    )
    monthly_seasonality["month_name"] = monthly_seasonality["month"].apply(
        lambda m: MONTH_NAMES[m - 1]
    )

    weekday_stats = (
        data.groupby("weekday", as_index=False)["sales"]
        .agg(total_sales="sum", avg_sales="mean")
    )
    weekday_stats["weekday"] = pd.Categorical(
        weekday_stats["weekday"], categories=WEEKDAY_ORDER, ordered=True
    )
    weekday_stats = weekday_stats.sort_values("weekday")

    store_stats = (
        data.groupby("store", as_index=False)["sales"]
        .agg(total_sales="sum", avg_sales="mean", max_sales="max")
        .sort_values("total_sales", ascending=False)
    )
    item_stats = (
        data.groupby("item", as_index=False)["sales"]
        .agg(total_sales="sum", avg_sales="mean", max_sales="max")
        .sort_values("total_sales", ascending=False)
    )
    store_item_stats = (
        data.groupby(["store", "item"], as_index=False)["sales"]
        .agg(total_sales="sum", avg_sales="mean")
        .sort_values("total_sales", ascending=False)
    )

    top_store = store_stats.iloc[0]
    bottom_store = store_stats.iloc[-1]
    top_item = item_stats.iloc[0]
    bottom_item = item_stats.iloc[-1]
    peak_month = monthly_seasonality.loc[monthly_seasonality["avg_sales"].idxmax()]
    low_month = monthly_seasonality.loc[monthly_seasonality["avg_sales"].idxmin()]
    peak_weekday = weekday_stats.loc[weekday_stats["avg_sales"].idxmax()]
    low_weekday = weekday_stats.loc[weekday_stats["avg_sales"].idxmin()]
    top_pair = store_item_stats.iloc[0]

    first_year_sales = float(yearly_totals.iloc[0]["total_sales"])
    last_year_sales = float(yearly_totals.iloc[-1]["total_sales"])
    overall_growth_pct = ((last_year_sales - first_year_sales) / first_year_sales) * 100.0

    summary: dict[str, Any] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(df[col].isna().sum()) for col in df.columns},
        "duplicate_rows": int(df.duplicated().sum()),
        "date_min": data["date"].min().strftime("%Y-%m-%d"),
        "date_max": data["date"].max().strftime("%Y-%m-%d"),
        "total_days": int(daily_totals["date"].nunique()),
        "unique_stores": int(data["store"].nunique()),
        "unique_items": int(data["item"].nunique()),
        "total_sales": int(data["sales"].sum()),
        "avg_sales_per_record": round(float(data["sales"].mean()), 2),
        "median_sales_per_record": round(float(data["sales"].median()), 2),
        "std_sales_per_record": round(float(data["sales"].std()), 2),
        "min_sales": int(data["sales"].min()),
        "max_sales": int(data["sales"].max()),
        "avg_total_daily_sales": round(float(daily_totals["sales"].mean()), 2),
        "peak_daily_sales": {
            "date": daily_totals.loc[daily_totals["sales"].idxmax(), "date"].strftime("%Y-%m-%d"),
            "total_sales": int(daily_totals["sales"].max()),
        },
        "lowest_daily_sales": {
            "date": daily_totals.loc[daily_totals["sales"].idxmin(), "date"].strftime("%Y-%m-%d"),
            "total_sales": int(daily_totals["sales"].min()),
        },
        "yearly_sales": [
            {
                "year": int(row["year"]),
                "total_sales": int(row["total_sales"]),
                "avg_record_sales": round(float(row["avg_record_sales"]), 2),
                "yoy_growth_pct": (
                    None if pd.isna(row["yoy_growth_pct"]) else round(float(row["yoy_growth_pct"]), 2)
                ),
            }
            for _, row in yearly_totals.iterrows()
        ],
        "overall_growth_pct": round(float(overall_growth_pct), 2),
        "monthly_seasonality": [
            {
                "month": int(row["month"]),
                "month_name": str(row["month_name"]),
                "avg_sales": round(float(row["avg_sales"]), 2),
                "total_sales": int(row["total_sales"]),
            }
            for _, row in monthly_seasonality.iterrows()
        ],
        "weekday_sales": [
            {
                "weekday": str(row["weekday"]),
                "avg_sales": round(float(row["avg_sales"]), 2),
                "total_sales": int(row["total_sales"]),
            }
            for _, row in weekday_stats.iterrows()
        ],
        "top_10_stores": [
            {
                "store": int(row["store"]),
                "total_sales": int(row["total_sales"]),
                "avg_sales": round(float(row["avg_sales"]), 2),
            }
            for _, row in store_stats.head(10).iterrows()
        ],
        "top_10_items": [
            {
                "item": int(row["item"]),
                "total_sales": int(row["total_sales"]),
                "avg_sales": round(float(row["avg_sales"]), 2),
            }
            for _, row in item_stats.head(10).iterrows()
        ],
        "highlights": {
            "top_store": int(top_store["store"]),
            "top_store_total_sales": int(top_store["total_sales"]),
            "bottom_store": int(bottom_store["store"]),
            "bottom_store_total_sales": int(bottom_store["total_sales"]),
            "top_item": int(top_item["item"]),
            "top_item_total_sales": int(top_item["total_sales"]),
            "bottom_item": int(bottom_item["item"]),
            "bottom_item_total_sales": int(bottom_item["total_sales"]),
            "peak_month_name": str(peak_month["month_name"]),
            "peak_month_avg_sales": round(float(peak_month["avg_sales"]), 2),
            "low_month_name": str(low_month["month_name"]),
            "low_month_avg_sales": round(float(low_month["avg_sales"]), 2),
            "peak_weekday": str(peak_weekday["weekday"]),
            "peak_weekday_avg_sales": round(float(peak_weekday["avg_sales"]), 2),
            "low_weekday": str(low_weekday["weekday"]),
            "low_weekday_avg_sales": round(float(low_weekday["avg_sales"]), 2),
            "top_store_item_pair": {
                "store": int(top_pair["store"]),
                "item": int(top_pair["item"]),
                "total_sales": int(top_pair["total_sales"]),
                "avg_sales": round(float(top_pair["avg_sales"]), 2),
            },
            "monthly_points_count": int(len(monthly_totals)),
        },
    }
    summary["business_insights"] = generate_business_insights(summary)
    return summary


def generate_business_insights(summary: dict[str, Any]) -> list[str]:
    """Generate factual, plain-English business insights strictly from computed metrics."""
    h = summary["highlights"]
    first_yr = summary["yearly_sales"][0]
    last_yr = summary["yearly_sales"][-1]
    pair = h["top_store_item_pair"]

    return [
        (
            f"Consistent Multi-Year Growth: Annual sales grew by {summary['overall_growth_pct']:.2f}% "
            f"from {first_yr['year']} ({first_yr['total_sales']:,} units) to "
            f"{last_yr['year']} ({last_yr['total_sales']:,} units)."
        ),
        (
            f"Strong Summer Peak Seasonality: Average unit sales peak in {h['peak_month_name']} "
            f"({h['peak_month_avg_sales']:.2f} units/record) and reach their lowest level in "
            f"{h['low_month_name']} ({h['low_month_avg_sales']:.2f} units/record)."
        ),
        (
            f"Weekend Demand Surge: {h['peak_weekday']} is the busiest day "
            f"({h['peak_weekday_avg_sales']:.2f} avg units), whereas {h['low_weekday']} is the quietest "
            f"({h['low_weekday_avg_sales']:.2f} avg units)."
        ),
        (
            f"Store Performance Gap: Store {h['top_store']} leads all stores with "
            f"{h['top_store_total_sales']:,} total units sold, compared to Store {h['bottom_store']} "
            f"at {h['bottom_store_total_sales']:,} units."
        ),
        (
            f"Top Product & Store-Item Leader: Item {h['top_item']} is the #1 product overall "
            f"({h['top_item_total_sales']:,} units), and Store {pair['store']} + Item {pair['item']} "
            f"is the highest-volume store-item pair ({pair['total_sales']:,} units, "
            f"{pair['avg_sales']:.2f} avg/day)."
        ),
    ]


def create_eda_charts(df: pd.DataFrame, outputs_dir: Path = OUTPUTS_DIR) -> list[Path]:
    """Generate and save all EDA charts inside the outputs directory."""
    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data["weekday"] = pd.Categorical(
        data["date"].dt.day_name(), categories=WEEKDAY_ORDER, ordered=True
    )

    saved_files: list[Path] = []

    # 1. outputs/sales_analysis.png (Daily trend, distribution, yearly growth, weekday seasonality)
    daily_df = data.groupby("date", as_index=False)["sales"].sum().sort_values("date")
    daily_df["rolling_30"] = daily_df["sales"].rolling(30).mean()
    yearly_df = data.groupby("year", as_index=False)["sales"].sum()
    weekday_df = data.groupby("weekday", as_index=False, observed=False)["sales"].mean()

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Retail Sales Exploratory Analysis Overview (2013-2017)", fontsize=15, fontweight="bold")

    # (a) Daily sales trend
    axes[0, 0].plot(daily_df["date"], daily_df["sales"], alpha=0.35, color="#4C72B0", label="Daily Total Sales")
    axes[0, 0].plot(daily_df["date"], daily_df["rolling_30"], color="#DD8452", linewidth=2, label="30-Day Moving Avg")
    axes[0, 0].set_title("Daily Total Sales Trend Across All Stores & Items")
    axes[0, 0].set_xlabel("Date")
    axes[0, 0].set_ylabel("Total Units Sold")
    axes[0, 0].legend()

    # (b) Sales distribution
    sns.histplot(data["sales"], bins=45, kde=True, color="#2E86AB", ax=axes[0, 1])
    axes[0, 1].set_title("Distribution of Daily Store-Item Sales")
    axes[0, 1].set_xlabel("Daily Sales Quantity (Units)")
    axes[0, 1].set_ylabel("Record Frequency")

    # (c) Yearly sales trend + YoY labels
    bars = axes[1, 0].bar(yearly_df["year"].astype(str), yearly_df["sales"], color="#55A868")
    axes[1, 0].set_title("Yearly Total Sales & Growth Pattern")
    axes[1, 0].set_xlabel("Year")
    axes[1, 0].set_ylabel("Total Units Sold")
    axes[1, 0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))
    for idx, bar in enumerate(bars):
        val = yearly_df.iloc[idx]["sales"]
        if idx > 0:
            prev = yearly_df.iloc[idx - 1]["sales"]
            pct = ((val - prev) / prev) * 100
            label = f"{val/1e6:.2f}M\n(+{pct:.1f}%)"
        else:
            label = f"{val/1e6:.2f}M"
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01, label,
                        ha="center", va="bottom", fontsize=9)
    axes[1, 0].set_ylim(0, yearly_df["sales"].max() * 1.18)

    # (d) Average sales by weekday
    sns.barplot(data=weekday_df, x="weekday", y="sales", color="#8172B3", ax=axes[1, 1])
    axes[1, 1].set_title("Average Sales by Day of Week")
    axes[1, 1].set_xlabel("Day of Week")
    axes[1, 1].set_ylabel("Average Units Sold per Record")
    axes[1, 1].tick_params(axis="x", rotation=25)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    sales_analysis_path = out_dir / "sales_analysis.png"
    fig.savefig(sales_analysis_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(sales_analysis_path)

    # 2. outputs/monthly_sales.png (Monthly trend & seasonal profile)
    monthly_ts = (
        data.assign(year_month=data["date"].dt.to_period("M").dt.to_timestamp())
        .groupby("year_month", as_index=False)["sales"]
        .sum()
    )
    monthly_season = data.groupby("month", as_index=False)["sales"].mean()
    monthly_season["month_name"] = monthly_season["month"].apply(lambda m: MONTH_NAMES[m - 1])

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    fig.suptitle("Monthly Sales Trends & Seasonality", fontsize=14, fontweight="bold")

    axes[0].plot(monthly_ts["year_month"], monthly_ts["sales"], marker="o", markersize=4, color="#1F77B4", label="Monthly Total Sales")
    axes[0].set_title("Monthly Total Sales Over Time (2013-2017)")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Total Units Sold")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}K"))
    axes[0].legend()

    sns.barplot(data=monthly_season, x="month_name", y="sales", color="#FF7F0E", ax=axes[1])
    axes[1].set_title("Monthly Seasonality (Average Sales by Calendar Month)")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Average Units Sold per Record")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    monthly_path = out_dir / "monthly_sales.png"
    fig.savefig(monthly_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(monthly_path)

    # 3. outputs/store_sales.png (Store-wise comparison & Top 10 stores)
    store_df = (
        data.groupby("store", as_index=False)["sales"]
        .agg(total_sales="sum", avg_sales="mean")
        .sort_values("total_sales", ascending=False)
    )
    store_df["store_label"] = store_df["store"].apply(lambda s: f"Store {s}")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=store_df, x="store_label", y="total_sales", palette="viridis", hue="store_label", legend=False, ax=ax)
    ax.set_title("Store-Wise Total Sales Comparison (Ranked Top 10 Stores)")
    ax.set_xlabel("Store ID")
    ax.set_ylabel("Total Units Sold (2013-2017)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.2f}M"))
    for p in ax.patches:
        ax.annotate(f"{p.get_height()/1e6:.2f}M", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, store_df["total_sales"].max() * 1.12)

    store_path = out_dir / "store_sales.png"
    fig.savefig(store_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(store_path)

    # 4. outputs/item_sales.png (All 50 items & Top 10 items)
    item_df = (
        data.groupby("item", as_index=False)["sales"]
        .sum()
        .sort_values("sales", ascending=False)
    )
    top10_items = item_df.head(10).copy()
    top10_items["item_label"] = top10_items["item"].apply(lambda i: f"Item {i}")

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    fig.suptitle("Item-Wise Sales Comparison", fontsize=14, fontweight="bold")

    axes[0].bar(item_df["item"].astype(str), item_df["sales"], color="#4C72B0")
    axes[0].set_title("All 50 Items Total Sales (Sorted Highest to Lowest)")
    axes[0].set_xlabel("Item ID")
    axes[0].set_ylabel("Total Units Sold")
    axes[0].tick_params(axis="x", rotation=90, labelsize=7)
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.2f}M"))

    sns.barplot(data=top10_items, y="item_label", x="sales", palette="magma", hue="item_label", legend=False, ax=axes[1])
    axes[1].set_title("Top 10 Best-Selling Items")
    axes[1].set_xlabel("Total Units Sold")
    axes[1].set_ylabel("Item ID")
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.2f}M"))

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    item_path = out_dir / "item_sales.png"
    fig.savefig(item_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(item_path)

    # 5. outputs/store_item_heatmap.png (Store-Item comparison heatmap for top 15 items)
    top15_item_ids = item_df.head(15)["item"].tolist()
    pivot_df = (
        data[data["item"].isin(top15_item_ids)]
        .groupby(["store", "item"])["sales"]
        .mean()
        .unstack(fill_value=0)
    )
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.heatmap(pivot_df, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax)
    ax.set_title("Store vs Top 15 Items: Average Daily Sales Heatmap")
    ax.set_xlabel("Item ID")
    ax.set_ylabel("Store ID")

    heatmap_path = out_dir / "store_item_heatmap.png"
    fig.savefig(heatmap_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(heatmap_path)

    logger.info("Saved %d EDA charts to %s", len(saved_files), out_dir)
    return saved_files


def run_eda(
    cleaned_path: Path = CLEANED_DATA_PATH,
    outputs_dir: Path = OUTPUTS_DIR,
) -> tuple[dict[str, Any], list[Path]]:
    """Execute full EDA analysis, save JSON summary, and export visualizations."""
    ensure_directories()
    df = load_cleaned_dataset(cleaned_path=cleaned_path)
    summary = compute_eda_summary(df)
    summary_path = Path(outputs_dir) / "eda_summary.json"
    save_json(summary, summary_path)
    logger.info("Saved EDA summary JSON to %s", summary_path)
    charts = create_eda_charts(df, outputs_dir=outputs_dir)
    return summary, charts


if __name__ == "__main__":
    eda_summary, chart_paths = run_eda()
    print("\n=== EDA DATASET SUMMARY ===")
    print(f"Dimensions: {eda_summary['rows']:,} rows x {eda_summary['columns']} columns")
    print(f"Date Range: {eda_summary['date_min']} to {eda_summary['date_max']} ({eda_summary['total_days']} days)")
    print(f"Unique Stores: {eda_summary['unique_stores']} | Unique Items: {eda_summary['unique_items']}")
    print(f"Total Sales: {eda_summary['total_sales']:,} units")
    print(f"Average Sales/Record: {eda_summary['avg_sales_per_record']} | Average Total Daily Sales: {eda_summary['avg_total_daily_sales']:,}")
    print("\n=== YEARLY SALES & GROWTH ===")
    for yr in eda_summary["yearly_sales"]:
        print(yr)
    print("\n=== KEY BUSINESS INSIGHTS ===")
    for idx, insight in enumerate(eda_summary["business_insights"], start=1):
        print(f"{idx}. {insight}")
    print("\n=== SAVED CHARTS ===")
    for path in chart_paths:
        print(f"- {path}")
