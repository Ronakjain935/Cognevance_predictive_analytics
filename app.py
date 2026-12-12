"""Interactive Streamlit Dashboard for AI-Based Retail Sales Prediction & Analytics."""

from datetime import date, timedelta
from pathlib import Path
import socket
import threading
import time
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from src.config import (
    API_BASE_URL,
    CLEANED_DATA_PATH,
    EVALUATION_RESULTS_PATH,
    MODEL_METADATA_PATH,
    OUTPUTS_DIR,
)
from src.eda import WEEKDAY_ORDER, compute_eda_summary, load_cleaned_dataset
from src.forecasting import forecast_to_dataframe, generate_forecast
from src.utils import (
    clear_prediction_history,
    get_prediction_history,
    load_json,
    save_forecast_batch,
)

st.set_page_config(
    page_title="Cognevance AI Sales Prediction & Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Support both Streamlit <1.50 (use_container_width) and >=1.50 (width="stretch")
_ST_PARTS = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
_WIDTH_KWARGS: dict[str, Any] = (
    {"width": "stretch"} if _ST_PARTS >= (1, 50) else {"use_container_width": True}
)


# ---------------------------------------------------------------------------
# Cached Data & Artifact Loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Loading cleaned retail sales dataset...")
def get_sales_data() -> pd.DataFrame:
    df = load_cleaned_dataset(CLEANED_DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner=False)
def get_eda_data() -> dict[str, Any]:
    summary_path = OUTPUTS_DIR / "eda_summary.json"
    if summary_path.exists():
        return load_json(summary_path)
    return compute_eda_summary(get_sales_data())


@st.cache_data(show_spinner=False)
def get_evaluation_table() -> pd.DataFrame:
    if EVALUATION_RESULTS_PATH.exists():
        return pd.read_csv(EVALUATION_RESULTS_PATH)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def get_metadata() -> dict[str, Any]:
    if MODEL_METADATA_PATH.exists():
        return load_json(MODEL_METADATA_PATH)
    return {}


@st.cache_data(show_spinner=False)
def get_test_eval_summary() -> dict[str, Any]:
    path = OUTPUTS_DIR / "test_evaluation_summary.json"
    if path.exists():
        return load_json(path)
    return {}


def check_api_status(api_url: str) -> dict[str, Any]:
    """Query FastAPI /health endpoint with short timeout."""
    try:
        resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=2.5)
        if resp.status_code == 200:
            return {"online": True, "payload": resp.json()}
        return {"online": False, "error": f"HTTP {resp.status_code}"}
    except Exception as exc:
        return {"online": False, "error": str(exc)}


# ---------------------------------------------------------------------------
# Sidebar Navigation & Backend Status
# ---------------------------------------------------------------------------

st.sidebar.title("Navigation")
PAGES = [
    "Overview Dashboard",
    "Sales Analytics",
    "Sales Forecasting",
    "Model Performance",
    "Prediction History",
    "Business Insights",
    "About Project",
]
selected_page = st.sidebar.radio("Go to Page", PAGES)

def _is_port_open(host: str, port: int) -> bool:
    """Return True if a TCP service is already listening on host:port."""
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


@st.cache_resource(show_spinner=False)
def ensure_embedded_api_running() -> str:
    """
    Start FastAPI inside a background daemon thread when localhost:8000 is not already running.

    This enables full FastAPI HTTP endpoints in single-process deployments such as
    Streamlit Community Cloud while sharing the in-memory cached model and dataset.
    """
    if _is_port_open("127.0.0.1", 8000):
        return "external"

    try:
        import uvicorn
        from api import app as fastapi_app

        class _BackgroundServer(uvicorn.Server):
            def install_signal_handlers(self) -> None:
                return

        config = uvicorn.Config(
            fastapi_app,
            host="127.0.0.1",
            port=8000,
            log_level="warning",
        )
        server = _BackgroundServer(config=config)
        thread = threading.Thread(
            target=server.run,
            daemon=True,
            name="embedded-fastapi-server",
        )
        thread.start()

        for _ in range(120):
            try:
                resp = requests.get("http://127.0.0.1:8000/health", timeout=0.5)
                if resp.status_code == 200:
                    return "embedded"
            except Exception:
                pass
            time.sleep(0.5)
    except Exception:
        return "failed"

    return "failed"


def _resolve_default_api_url() -> str:
    """Read API_BASE_URL from Streamlit secrets when deployed, else environment/config."""
    try:
        if "API_BASE_URL" in st.secrets:
            return str(st.secrets["API_BASE_URL"])
    except Exception:
        pass
    return API_BASE_URL


st.sidebar.divider()
st.sidebar.subheader("Backend API Connection")
default_api_url = _resolve_default_api_url()
is_local_default = default_api_url.strip().startswith(("http://127.0.0.1", "http://localhost"))
backend_mode = ensure_embedded_api_running() if is_local_default else "remote"

api_url = st.sidebar.text_input(
    "FastAPI Base URL",
    value=default_api_url,
    help="Uses built-in FastAPI on 127.0.0.1:8000 automatically, or enter a remote FastAPI URL.",
)
api_status = check_api_status(api_url)
if api_status["online"]:
    model_label = api_status["payload"].get("model_name", "Loaded")
    suffix = " • Embedded" if backend_mode == "embedded" else ""
    st.sidebar.success(f"FastAPI Online ({model_label}{suffix})")
elif api_url.strip().startswith(("http://127.0.0.1", "http://localhost")):
    st.sidebar.info("Built-in ML Engine Active (Standalone Mode)")
else:
    st.sidebar.warning("Remote FastAPI Unreachable — Built-in ML fallback active")


# ---------------------------------------------------------------------------
# Page 1: Overview Dashboard
# ---------------------------------------------------------------------------


def render_overview_page() -> None:
    st.title("AI-Based Retail Sales Prediction & Predictive Analytics")
    st.caption("Cognevance Technologies — Level 3 Advanced AI/ML Internship Project")

    eda = get_eda_data()
    meta = get_metadata()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Records", f"{eda['rows']:,}")
    c2.metric("Total Units Sold", f"{eda['total_sales']:,}")
    c3.metric("Unique Stores", str(eda["unique_stores"]))
    c4.metric("Unique Items", str(eda["unique_items"]))
    c5.metric("Avg Sales / Record", f"{eda['avg_sales_per_record']:.2f}")

    st.info(
        f"**Dataset Span:** `{eda['date_min']}` to `{eda['date_max']}` "
        f"({eda['total_days']:,} days) | **Average Total Daily Sales:** "
        f"`{eda['avg_total_daily_sales']:,.2f}` units/day | "
        f"**Active Best Model:** `{meta.get('model_name', 'Random Forest Regressor')}`"
    )

    col_left, col_right = st.columns([1.3, 1.0])
    with col_left:
        st.subheader("Yearly Total Sales Growth")
        yearly_df = pd.DataFrame(eda["yearly_sales"])
        fig = px.bar(
            yearly_df,
            x="year",
            y="total_sales",
            text_auto=".3s",
            color="total_sales",
            color_continuous_scale="Blues",
            labels={"year": "Year", "total_sales": "Total Units Sold"},
        )
        fig.update_layout(showlegend=False, coloraxis_showscale=False, height=360)
        st.plotly_chart(fig, **_WIDTH_KWARGS)

    with col_right:
        st.subheader("Key Business Insights")
        for idx, insight in enumerate(eda.get("business_insights", []), start=1):
            st.markdown(f"**{idx}.** {insight}")


# ---------------------------------------------------------------------------
# Page 2: Sales Analytics
# ---------------------------------------------------------------------------


def render_analytics_page() -> None:
    st.title("Interactive Sales Analytics")
    df = get_sales_data()

    all_stores = sorted(df["store"].unique().tolist())
    all_items = sorted(df["item"].unique().tolist())
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()

    with st.expander("Filter Dataset", expanded=True):
        f1, f2, f3 = st.columns(3)
        selected_stores = f1.multiselect("Stores", all_stores, default=all_stores)
        selected_items = f2.multiselect("Items (leave empty for all)", all_items, default=[])
        date_range = f3.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_date, max_date

    filtered = df[(df["date"].dt.date >= start_d) & (df["date"].dt.date <= end_d)]
    if selected_stores:
        filtered = filtered[filtered["store"].isin(selected_stores)]
    if selected_items:
        filtered = filtered[filtered["item"].isin(selected_items)]

    if filtered.empty:
        st.warning("No records match the current filter criteria.")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Filtered Records", f"{len(filtered):,}")
    m2.metric("Filtered Total Sales", f"{int(filtered['sales'].sum()):,}")
    m3.metric("Filtered Avg Sales", f"{filtered['sales'].mean():.2f}")

    # Daily & Monthly charts
    daily_agg = filtered.groupby("date", as_index=False)["sales"].sum().sort_values("date")
    daily_agg["rolling_30d"] = daily_agg["sales"].rolling(30).mean()

    fig_daily = go.Figure()
    fig_daily.add_trace(go.Scatter(x=daily_agg["date"], y=daily_agg["sales"], mode="lines", name="Daily Total Sales", opacity=0.45))
    fig_daily.add_trace(go.Scatter(x=daily_agg["date"], y=daily_agg["rolling_30d"], mode="lines", name="30-Day Rolling Mean", line=dict(width=2.5)))
    fig_daily.update_layout(title="Daily Sales Trend", xaxis_title="Date", yaxis_title="Units Sold", height=380)
    st.plotly_chart(fig_daily, **_WIDTH_KWARGS)

    c1, c2 = st.columns(2)
    with c1:
        monthly_agg = (
            filtered.assign(month_period=filtered["date"].dt.to_period("M").dt.to_timestamp())
            .groupby("month_period", as_index=False)["sales"]
            .sum()
        )
        fig_monthly = px.line(
            monthly_agg,
            x="month_period",
            y="sales",
            markers=True,
            title="Monthly Total Sales",
            labels={"month_period": "Month", "sales": "Total Units Sold"},
        )
        st.plotly_chart(fig_monthly, **_WIDTH_KWARGS)

    with c2:
        weekday_agg = filtered.assign(weekday=filtered["date"].dt.day_name()).groupby("weekday", as_index=False)["sales"].mean()
        weekday_agg["weekday"] = pd.Categorical(weekday_agg["weekday"], categories=WEEKDAY_ORDER, ordered=True)
        weekday_agg = weekday_agg.sort_values("weekday")
        fig_wd = px.bar(
            weekday_agg,
            x="weekday",
            y="sales",
            title="Average Sales by Weekday",
            labels={"weekday": "Day of Week", "sales": "Avg Units Sold"},
            color="sales",
            color_continuous_scale="Teal",
        )
        fig_wd.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_wd, **_WIDTH_KWARGS)

    c3, c4 = st.columns(2)
    with c3:
        store_agg = filtered.groupby("store", as_index=False)["sales"].sum().sort_values("sales", ascending=False)
        store_agg["store"] = store_agg["store"].apply(lambda s: f"Store {s}")
        fig_store = px.bar(
            store_agg,
            x="store",
            y="sales",
            title="Store-Wise Total Sales",
            labels={"store": "Store", "sales": "Total Units Sold"},
            color="sales",
            color_continuous_scale="Viridis",
        )
        fig_store.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_store, **_WIDTH_KWARGS)

    with c4:
        item_agg = filtered.groupby("item", as_index=False)["sales"].sum().sort_values("sales", ascending=False).head(15)
        item_agg["item"] = item_agg["item"].apply(lambda i: f"Item {i}")
        fig_item = px.bar(
            item_agg,
            x="sales",
            y="item",
            orientation="h",
            title="Top 15 Items by Sales (Filtered)",
            labels={"item": "Item", "sales": "Total Units Sold"},
            color="sales",
            color_continuous_scale="Magma",
        )
        fig_item.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
        st.plotly_chart(fig_item, **_WIDTH_KWARGS)


# ---------------------------------------------------------------------------
# Page 3: Sales Forecasting
# ---------------------------------------------------------------------------


def render_forecasting_page() -> None:
    st.title("Future Sales Forecasting")
    st.markdown(
        "Select a store, item, start date, and forecast horizon to generate recursive "
        "daily demand predictions powered by the trained machine learning model."
    )

    df = get_sales_data()
    stores = sorted(df["store"].unique().tolist())
    items = sorted(df["item"].unique().tolist())

    with st.form("forecast_form"):
        col1, col2, col3, col4 = st.columns(4)
        store_id = col1.selectbox("Store ID", options=stores, index=0)
        item_id = col2.selectbox("Item ID", options=items, index=0)
        start_date = col3.date_input("Forecast Start Date", value=date(2018, 1, 1))
        horizon_days = col4.slider("Forecast Horizon (Days)", min_value=1, max_value=180, value=30)
        submitted = st.form_submit_button("Predict Sales", type="primary")

    if submitted:
        result: dict[str, Any] | None = None
        source_mode = "FastAPI REST API"

        with st.spinner("Generating multi-step sales forecast..."):
            if api_status["online"]:
                try:
                    resp = requests.post(
                        f"{api_url.rstrip('/')}/forecast",
                        json={
                            "store_id": int(store_id),
                            "item_id": int(item_id),
                            "start_date": start_date.isoformat(),
                            "horizon_days": int(horizon_days),
                        },
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        result = resp.json()
                    else:
                        detail = resp.json().get("detail", resp.text)
                        st.error(f"API Error ({resp.status_code}): {detail}")
                except requests.RequestException:
                    result = None

            if result is None:
                source_mode = "Built-in Shared ML Engine"
                try:
                    result = generate_forecast(
                        store_id=int(store_id),
                        item_id=int(item_id),
                        start_date=start_date.isoformat(),
                        horizon_days=int(horizon_days),
                    )
                    save_forecast_batch(
                        store_id=result["store_id"],
                        item_id=result["item_id"],
                        daily_forecasts=result["forecasts"],
                        forecast_method=f"multi_day_{horizon_days}d ({result['model_name']})",
                    )
                except Exception as exc:
                    st.error(f"Forecasting failed: {exc}")

        if result is not None:
            st.session_state["last_forecast"] = result
            st.session_state["last_forecast_source"] = source_mode

    if "last_forecast" in st.session_state:
        res = st.session_state["last_forecast"]
        src = st.session_state.get("last_forecast_source", "FastAPI REST API")
        st.success(f"Forecast generated via **{src}** using `{res['model_name']}`.")
        if res.get("warning"):
            st.warning(res["warning"])

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Store / Item", f"Store {res['store_id']} | Item {res['item_id']}")
        k2.metric("Total Forecast Sales", f"{res['total_forecast_sales']:,.2f}")
        k3.metric("Daily Average Forecast", f"{res['average_daily_forecast']:.2f}")
        k4.metric("Horizon", f"{res['horizon_days']} Days")

        forecast_df = forecast_to_dataframe(res)
        forecast_df["date"] = pd.to_datetime(forecast_df["date"])

        # Combine recent 30 days of historical actuals with forecast for visual continuity
        hist_slice = (
            df[(df["store"] == res["store_id"]) & (df["item"] == res["item_id"])]
            .loc[lambda d: d["date"] < pd.Timestamp(res["start_date"])]
            .sort_values("date")
            .tail(30)
        )

        fig = go.Figure()
        if not hist_slice.empty:
            fig.add_trace(
                go.Scatter(
                    x=hist_slice["date"],
                    y=hist_slice["sales"],
                    mode="lines+markers",
                    name="Recent Historical Actuals",
                    line=dict(color="#1F77B4"),
                )
            )
        fig.add_trace(
            go.Scatter(
                x=forecast_df["date"],
                y=forecast_df["predicted_sales"],
                mode="lines+markers",
                name="Predicted Sales Forecast",
                line=dict(color="#FF7F0E", dash="dash"),
            )
        )
        fig.update_layout(
            title=f"Store {res['store_id']} — Item {res['item_id']} Sales Forecast ({res['start_date']} to {res['end_date']})",
            xaxis_title="Date",
            yaxis_title="Predicted Units",
            height=420,
        )
        st.plotly_chart(fig, **_WIDTH_KWARGS)

        st.caption(res["disclaimer"])
        st.dataframe(
            forecast_df.assign(date=forecast_df["date"].dt.strftime("%Y-%m-%d")),
            **_WIDTH_KWARGS,
        )
        csv_bytes = forecast_df.assign(date=forecast_df["date"].dt.strftime("%Y-%m-%d")).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Forecast Results as CSV",
            data=csv_bytes,
            file_name=f"forecast_store{res['store_id']}_item{res['item_id']}_{res['start_date']}.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Page 4: Model Performance
# ---------------------------------------------------------------------------


def render_model_performance_page() -> None:
    st.title("Machine Learning Model Performance & Evaluation")
    eval_df = get_evaluation_table()
    meta = get_metadata()
    test_summary = get_test_eval_summary()

    if eval_df.empty:
        st.warning("Evaluation results not found. Run `python -m src.train` and `python -m src.evaluate` first.")
        return

    best_model = meta.get("model_name", str(eval_df.sort_values("RMSE").iloc[0]["Model"]))
    test_metrics = meta.get("test_metrics", test_summary.get("test_metrics", {}))

    st.success(f"**Best Selected Model (Lowest Validation RMSE):** `{best_model}`")

    if test_metrics:
        st.subheader("Untouched Test Period Metrics (2017-07-01 to 2017-12-31)")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Test MAE", f"{test_metrics.get('mae', 0):.4f}")
        t2.metric("Test MSE", f"{test_metrics.get('mse', 0):.4f}")
        t3.metric("Test RMSE", f"{test_metrics.get('rmse', 0):.4f}")
        t4.metric("Test R² Score", f"{test_metrics.get('r2', 0):.4f}")

    st.subheader("Validation Model Comparison Table")
    st.dataframe(eval_df, **_WIDTH_KWARGS)

    fig_cmp = px.bar(
        eval_df.melt(id_vars="Model", value_vars=["MAE", "RMSE"], var_name="Metric", value_name="Error"),
        x="Model",
        y="Error",
        color="Metric",
        barmode="group",
        title="Validation Error Comparison (Lower is Better)",
    )
    st.plotly_chart(fig_cmp, **_WIDTH_KWARGS)

    st.info(
        "**Understanding the Metrics:** MAE is average unit error, MSE penalizes large errors by squaring them, "
        "RMSE brings squared error back into unit scale, and R² explains how much variance in daily sales the "
        "model captures (R² is a regression goodness-of-fit metric, not classification accuracy)."
    )

    avp_path = OUTPUTS_DIR / "actual_vs_predicted.png"
    res_path = OUTPUTS_DIR / "residual_analysis.png"
    c1, c2 = st.columns(2)
    if avp_path.exists():
        c1.image(str(avp_path), caption="Actual vs. Predicted Sales (Untouched Test Period)")
    if res_path.exists():
        c2.image(str(res_path), caption="Residual Distribution & Error Analysis")


# ---------------------------------------------------------------------------
# Page 5: Prediction History
# ---------------------------------------------------------------------------


def render_history_page() -> None:
    st.title("Prediction History (SQLite Storage)")
    col_f1, col_f2, col_f3, col_btn = st.columns([1, 1, 1, 1])
    limit = col_f1.selectbox("Max Records", [25, 50, 100, 250], index=1)
    store_filter = col_f2.number_input("Filter Store ID (0 = All)", min_value=0, max_value=10, value=0)
    item_filter = col_f3.number_input("Filter Item ID (0 = All)", min_value=0, max_value=50, value=0)

    if col_btn.button("Clear Prediction History", type="secondary"):
        cleared_via_api = False
        if api_status["online"]:
            try:
                resp = requests.delete(f"{api_url.rstrip('/')}/prediction-history", timeout=3)
                if resp.status_code == 200:
                    st.success("Cleared prediction history via FastAPI.")
                    cleared_via_api = True
            except requests.RequestException:
                pass
        if not cleared_via_api:
            clear_prediction_history()
            st.success("Cleared local prediction history.")

    s_val = None if store_filter == 0 else int(store_filter)
    i_val = None if item_filter == 0 else int(item_filter)

    records: list[dict[str, Any]] = []
    loaded_via_api = False
    if api_status["online"]:
        try:
            params: dict[str, Any] = {"limit": int(limit)}
            if s_val is not None:
                params["store_id"] = s_val
            if i_val is not None:
                params["item_id"] = i_val
            resp = requests.get(f"{api_url.rstrip('/')}/prediction-history", params=params, timeout=3)
            if resp.status_code == 200:
                records = resp.json().get("records", [])
                loaded_via_api = True
        except requests.RequestException:
            pass
    if not loaded_via_api:
        records = get_prediction_history(limit=int(limit), store_id=s_val, item_id=i_val)

    if not records:
        st.info("No prediction history recorded yet. Run a forecast on the 'Sales Forecasting' page!")
        return

    hist_df = pd.DataFrame(records)
    st.metric("Displayed History Records", len(hist_df))
    st.dataframe(hist_df, **_WIDTH_KWARGS)


# ---------------------------------------------------------------------------
# Page 6: Business Insights
# ---------------------------------------------------------------------------


def render_insights_page() -> None:
    st.title("Data-Driven Business Insights & Recommendations")
    eda = get_eda_data()

    st.subheader("Key Findings from Historical Data")
    for idx, insight in enumerate(eda.get("business_insights", []), start=1):
        st.markdown(f"- **{idx}.** {insight}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Top Performing Stores")
        stores_df = pd.DataFrame(eda["top_10_stores"])
        fig_s = px.bar(
            stores_df,
            x="store",
            y="total_sales",
            text_auto=".3s",
            labels={"store": "Store ID", "total_sales": "Total Units Sold"},
        )
        st.plotly_chart(fig_s, **_WIDTH_KWARGS)
        st.dataframe(stores_df, **_WIDTH_KWARGS)

    with c2:
        st.subheader("Best-Selling Items (Top 10)")
        items_df = pd.DataFrame(eda["top_10_items"])
        fig_i = px.bar(
            items_df,
            x="item",
            y="total_sales",
            text_auto=".3s",
            labels={"item": "Item ID", "total_sales": "Total Units Sold"},
        )
        st.plotly_chart(fig_i, **_WIDTH_KWARGS)
        st.dataframe(items_df, **_WIDTH_KWARGS)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Monthly Seasonality Pattern")
        month_df = pd.DataFrame(eda["monthly_seasonality"])
        fig_m = px.line(
            month_df,
            x="month_name",
            y="avg_sales",
            markers=True,
            labels={"month_name": "Month", "avg_sales": "Average Sales / Record"},
        )
        st.plotly_chart(fig_m, **_WIDTH_KWARGS)

    with c4:
        st.subheader("Actionable Inventory Recommendations")
        h = eda["highlights"]
        st.markdown(
            f"""
            1. **Summer Stock Ramp-Up:** Increase inventory safety buffers ahead of **{h['peak_month_name']}**
               (highest average sales at `{h['peak_month_avg_sales']}` units/record) and scale down replenishment
               during **{h['low_month_name']}** (`{h['low_month_avg_sales']}` units/record) to reduce holding costs.
            2. **Weekend Staffing & Replenishment:** Schedule restocking before **{h['peak_weekday']}**
               (`{h['peak_weekday_avg_sales']}` avg units) while scheduling maintenance/audits on **{h['low_weekday']}**
               (`{h['low_weekday_avg_sales']}` avg units).
            3. **Store-Tier Allocation:** Prioritize high-throughput supply allocation for **Store {h['top_store']}**
               and **Store {eda['top_10_stores'][1]['store']}**, while auditing assortment mix in **Store {h['bottom_store']}**.
            4. **Hero SKU Protection:** Prevent stockouts on **Item {h['top_item']}** and top pair
               **Store {h['top_store_item_pair']['store']} + Item {h['top_store_item_pair']['item']}**.
            """
        )


# ---------------------------------------------------------------------------
# Page 7: About Project
# ---------------------------------------------------------------------------


def render_about_page() -> None:
    st.title("About This Project")
    st.markdown(
        """
        ### AI-Based Retail Sales Prediction and Predictive Analytics System
        Developed for **Cognevance Technologies (Level 3 – Advanced AI/ML Internship)**.

        #### Problem Statement
        Retail businesses suffer revenue loss from stockouts during peak demand and excess holding costs
        during slow periods. Manual spreadsheets cannot capture overlapping multi-year trends, seasonal
        swings, and store-item dynamics across 500 store-item combinations.

        #### Objectives
        - Clean and validate 913,000 daily retail sales records (`2013–2017`).
        - Uncover store, product, weekly, and seasonal trends through automated EDA.
        - Engineer leakage-free calendar, lag, rolling, and exponentially weighted features.
        - Compare Linear Regression, Decision Tree, Random Forest, and Gradient Boosting using chronological splits.
        - Deploy predictions via a FastAPI REST API, SQLite history database, and Streamlit dashboard.

        #### Technology Stack
        - **Data & ML:** Python, Pandas, NumPy, Scikit-learn, Joblib
        - **Visualization:** Matplotlib, Seaborn, Plotly
        - **Deployment & Storage:** FastAPI, Uvicorn, Streamlit, SQLite
        - **Quality Assurance:** Pytest, HTTPX, Git & GitHub

        #### System Architecture
        ```text
        Historical CSV -> Data Loader -> Preprocessing -> EDA -> Feature Engineering
               -> Chronological Train/Val/Test -> Model Selection -> best_model.joblib
               -> Shared Predict & Forecast Modules -> FastAPI & Streamlit -> SQLite History
        ```

        #### Limitations & Future Scope
        - **Limitations:** Current dataset lacks price, promotion, holiday flags, and weather variables; recursive
          long-horizon forecasts accumulate uncertainty over time.
        - **Future Scope:** Incorporate external regressors (promotions, holidays, pricing), add LightGBM/XGBoost
          comparisons, implement scheduled model retraining pipelines, and deploy with Docker + cloud hosting.
        """
    )


# ---------------------------------------------------------------------------
# Page Router
# ---------------------------------------------------------------------------

PAGE_HANDLERS = {
    "Overview Dashboard": render_overview_page,
    "Sales Analytics": render_analytics_page,
    "Sales Forecasting": render_forecasting_page,
    "Model Performance": render_model_performance_page,
    "Prediction History": render_history_page,
    "Business Insights": render_insights_page,
    "About Project": render_about_page,
}

PAGE_HANDLERS[selected_page]()
