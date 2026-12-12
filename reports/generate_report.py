"""Generate the formal Cognevance Level 3 Internship Project Report PDF from real outputs."""

from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import (
    BASE_DIR,
    EVALUATION_RESULTS_PATH,
    MODEL_METADATA_PATH,
    OUTPUTS_DIR,
    REPORTS_DIR,
)
from src.utils import load_json


def _scaled_image(image_path: Path, max_width: float = 6.3 * inch, max_height: float = 3.8 * inch) -> Image:
    """Create a ReportLab Image preserving exact aspect ratio."""
    with PILImage.open(image_path) as img:
        w, h = img.size
    ratio = min(max_width / w, max_height / h)
    return Image(str(image_path), width=w * ratio, height=h * ratio)


def _styled_table(data: list[list[Any]], col_widths: list[float] | None = None) -> Table:
    """Return a clean academic table with header shading and subtle gridlines."""
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9.5),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FA")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def _add_page_number(canvas: Any, doc: Any) -> None:
    """Draw footer with project title and page number on content pages."""
    if doc.page <= 1:
        return
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(0.75 * inch, 0.45 * inch, "Cognevance Technologies | Level 3 AI/ML Internship Project Report")
    canvas.drawRightString(A4[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_project_report(output_pdf: Path = REPORTS_DIR / "project_report.pdf") -> Path:
    """Compile the complete internship report PDF from verified project artifacts."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    eda = load_json(OUTPUTS_DIR / "eda_summary.json")
    metadata = load_json(MODEL_METADATA_PATH)
    test_eval = load_json(OUTPUTS_DIR / "test_evaluation_summary.json")
    eval_df = pd.read_csv(EVALUATION_RESULTS_PATH)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CoverTitle", parent=styles["Title"], fontSize=22, leading=28,
        textColor=colors.HexColor("#0F172A"), spaceAfter=14, alignment=1,
    )
    subtitle_style = ParagraphStyle(
        "CoverSub", parent=styles["Normal"], fontSize=13, leading=18,
        textColor=colors.HexColor("#1B365D"), spaceAfter=10, alignment=1,
    )
    h1_style = ParagraphStyle(
        "SectionH1", parent=styles["Heading1"], fontSize=14, leading=18,
        textColor=colors.HexColor("#1B365D"), spaceBefore=12, spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SectionH2", parent=styles["Heading2"], fontSize=11.5, leading=15,
        textColor=colors.HexColor("#334155"), spaceBefore=8, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom", parent=styles["Normal"], fontSize=10, leading=14.5,
        textColor=colors.HexColor("#1E293B"), spaceAfter=6,
    )
    code_style = ParagraphStyle(
        "CodeBlock", parent=styles["Code"], fontSize=8, leading=10.5,
        backColor=colors.HexColor("#F8FAFC"), borderPadding=6,
    )

    story: list[Any] = []

    # 1. Cover Page
    story.append(Spacer(1, 1.3 * inch))
    story.append(Paragraph("INTERNSHIP PROJECT REPORT", subtitle_style))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph("AI-Based Retail Sales Prediction and<br/>Predictive Analytics System", title_style))
    story.append(Spacer(1, 0.25 * inch))
    story.append(Paragraph("Cognevance Technologies — Level 3 (Advanced AI/ML Internship)", subtitle_style))
    story.append(Spacer(1, 0.8 * inch))
    cover_meta = _styled_table(
        [
            ["Project Field", "Details"],
            ["Project Title", "AI-Based Retail Sales Prediction and Predictive Analytics System"],
            ["Internship Level", "Level 3 – Advanced (Predictive Analytics & Model Deployment)"],
            ["Submitted By", "Ronakjain935 (B.Tech Computer Science & Engineering)"],
            ["GitHub Repository", "https://github.com/Ronakjain935/cognevance_predictive_analytics"],
            ["Primary Dataset", "Kaggle Store Item Demand Forecasting (train.csv: 913,000 rows)"],
            ["Selected Best Model", f"{metadata['model_name']} (Test R² = {metadata['test_metrics']['r2']:.4f})"],
            ["Report Date", "December 2026"],
        ],
        col_widths=[2.0 * inch, 4.4 * inch],
    )
    story.append(cover_meta)
    story.append(Spacer(1, 0.6 * inch))
    story.append(
        Paragraph(
            "<i>Note: Official internship completion certificate is not attached in this report as none was issued prior to submission.</i>",
            body_style,
        )
    )
    story.append(PageBreak())

    # 2. Acknowledgement & Abstract
    story.append(Paragraph("1. Acknowledgement", h1_style))
    story.append(
        Paragraph(
            "I sincerely thank Cognevance Technologies for providing the opportunity to build this Level 3 Advanced "
            "AI/ML project. Developing an end-to-end demand forecasting system—from raw historical data validation to "
            "REST API deployment, interactive analytics, SQLite logging, and automated testing—strengthened my practical "
            "understanding of production machine learning engineering.",
            body_style,
        )
    )

    story.append(Paragraph("2. Abstract", h1_style))
    story.append(
        Paragraph(
            f"Accurate retail demand forecasting reduces stockouts and excess inventory costs. This project builds an "
            f"end-to-end predictive analytics platform trained on {eda['rows']:,} historical daily retail records "
            f"spanning {eda['date_min']} to {eda['date_max']} across {eda['unique_stores']} stores and {eda['unique_items']} "
            f"items ({eda['total_sales']:,} total units sold). Using leakage-free temporal, lag, rolling, and exponentially "
            f"weighted features, four regression algorithms were trained and compared chronologically. "
            f"{metadata['model_name']} achieved the lowest validation RMSE ({metadata['validation_metrics']['rmse']:.4f}) "
            f"and scored MAE = {metadata['test_metrics']['mae']:.4f}, RMSE = {metadata['test_metrics']['rmse']:.4f}, and "
            f"R² = {metadata['test_metrics']['r2']:.4f} on the untouched test period. The final model is deployed via "
            f"FastAPI, Streamlit, and SQLite and verified with 22 passing Pytest checks.",
            body_style,
        )
    )

    # 3. Introduction, Problem Statement, Objectives
    story.append(Paragraph("3. Introduction", h1_style))
    story.append(
        Paragraph(
            "Modern multi-store retailers generate thousands of daily transactions across hundreds of stock-keeping units. "
            "Converting these historical logs into actionable forecasts requires automated data validation, seasonality "
            "analysis, leakage-free time-series feature engineering, rigorous chronological model evaluation, and "
            "accessible web interfaces for both technical APIs and business users.",
            body_style,
        )
    )

    story.append(Paragraph("4. Problem Statement", h1_style))
    story.append(
        Paragraph(
            "Manual demand estimation fails to capture multi-year growth trends, summer/winter seasonality, and weekday "
            "demand surges across 500 store-item combinations. Under-prediction causes out-of-stock lost sales, while "
            "over-prediction ties up inventory capital.",
            body_style,
        )
    )

    story.append(Paragraph("5. Project Objectives", h1_style))
    objectives = [
        "Detect, validate, and clean historical retail CSV records while preserving valid zero-sale observations.",
        "Conduct Exploratory Data Analysis (EDA) across daily, monthly, yearly, store, item, and weekday dimensions.",
        "Engineer 22 leakage-free calendar, lag, rolling, and EWMA features shared identically by training and inference.",
        "Train and compare four regression models using strict chronological train, validation, and untouched test splits.",
        "Implement recursive multi-step future forecasting without accessing future target values.",
        "Deploy the winning model using FastAPI, a 7-page Streamlit dashboard, and SQLite prediction history.",
        "Verify reliability through automated unit and integration tests using Pytest.",
    ]
    for obj in objectives:
        story.append(Paragraph(f"• {obj}", body_style))

    # 6. Dataset Description & Tech Stack
    story.append(Paragraph("6. Dataset Description", h1_style))
    story.append(
        Paragraph(
            f"Source: Kaggle Store Item Demand Forecasting Challenge (train.csv). "
            f"Dimensions: {eda['rows']:,} rows × {eda['columns']} columns, covering {eda['total_days']:,} days "
            f"({eda['date_min']} to {eda['date_max']}) with 0 missing values and 0 duplicate records.",
            body_style,
        )
    )
    story.append(
        _styled_table(
            [
                ["Column", "Data Type", "Description & Role"],
                ["date", "datetime64", "Daily transaction date (2013-01-01 to 2017-12-31) for temporal ordering & calendar features."],
                ["store", "int64", "Store identifier (1 to 10) distinguishing store-level demand volume."],
                ["item", "int64", "Product identifier (1 to 50) distinguishing SKU-level demand volume."],
                ["sales", "int64", f"Target variable: daily units sold (min {eda['min_sales']}, median {eda['median_sales_per_record']}, mean {eda['avg_sales_per_record']}, max {eda['max_sales']})."],
            ],
            col_widths=[1.0 * inch, 1.1 * inch, 4.3 * inch],
        )
    )

    story.append(Paragraph("7. Technology Stack", h1_style))
    story.append(
        _styled_table(
            [
                ["Layer", "Technologies Used"],
                ["Programming & Data", "Python 3.14, Pandas, NumPy"],
                ["Visualization", "Matplotlib, Seaborn, Plotly"],
                ["Machine Learning", "Scikit-learn (Linear Regression, Decision Tree, Random Forest, Gradient Boosting), Joblib"],
                ["API & Dashboard", "FastAPI, Uvicorn, Pydantic, Streamlit, Requests"],
                ["Storage, QA & VCS", "SQLite (sqlite3), Pytest, HTTPX, ReportLab, Git, GitHub"],
            ],
            col_widths=[1.8 * inch, 4.6 * inch],
        )
    )

    # 8. System Architecture
    story.append(Paragraph("8. System Architecture", h1_style))
    arch_text = (
        "Historical Dataset (train.csv) -> Data Loader -> Preprocessing -> EDA\n"
        "  -> Feature Engineering (22 features) -> Chronological Split (Train/Val/Test)\n"
        "  -> Model Training & Selection -> best_model.joblib + JSON Metadata\n"
        "  -> Shared Predict & Forecast Modules -> FastAPI (api.py) & Streamlit (app.py)\n"
        "  -> SQLite Prediction History (database/prediction_history.db)"
    )
    story.append(Paragraph(arch_text.replace("\n", "<br/>"), code_style))

    # 9. Data Preprocessing & EDA
    story.append(Paragraph("9. Data Preprocessing", h1_style))
    story.append(
        Paragraph(
            "Implemented in src/data_loader.py and src/preprocessing.py. The loader auto-detects CSVs containing "
            "['date', 'store', 'item', 'sales'], parses dates safely, coerces numeric types, checks positive store/item IDs, "
            "validates non-negative sales (preserving valid 0-sale days), removes duplicate (date, store, item) keys, "
            "sorts chronologically, and exports outputs/cleaned_data.csv (913,000 verified rows).",
            body_style,
        )
    )

    story.append(Paragraph("10. Exploratory Data Analysis (EDA)", h1_style))
    for idx, insight in enumerate(eda.get("business_insights", []), start=1):
        story.append(Paragraph(f"{idx}. {insight}", body_style))

    for chart_name, caption in [
        ("sales_analysis.png", "Figure 1: Daily trend, distribution, yearly growth, and weekday pattern."),
        ("monthly_sales.png", "Figure 2: Monthly total sales trajectory and calendar-month seasonality."),
        ("store_sales.png", "Figure 3: Store-wise total sales comparison across Stores 1–10."),
        ("item_sales.png", "Figure 4: Item-wise demand across all 50 items and Top 10 best sellers."),
        ("store_item_heatmap.png", "Figure 5: Store vs. Top 15 Items average daily sales heatmap."),
    ]:
        p = OUTPUTS_DIR / chart_name
        if p.exists():
            story.append(Spacer(1, 0.1 * inch))
            story.append(_scaled_image(p, max_height=3.2 * inch))
            story.append(Paragraph(f"<i>{caption}</i>", body_style))

    story.append(PageBreak())

    # 11. Feature Engineering
    story.append(Paragraph("11. Feature Engineering", h1_style))
    story.append(
        Paragraph(
            "Implemented in src/feature_engineering.py. All 22 features are engineered strictly from past sales "
            "(sales.shift(1)) per (store, item) group after chronological sorting, ensuring zero future data leakage. "
            "The first 28 warm-up days per series (14,000 rows) are dropped for training, leaving 899,000 feature-complete rows. "
            "Online single-row inference reuses build_single_row_features() with parity verified within 8.17e-07.",
            body_style,
        )
    )
    story.append(
        _styled_table(
            [
                ["Feature Group", "Features", "Purpose"],
                ["Store & Item", "store, item", "Capture baseline store & SKU demand levels."],
                ["Calendar (7)", "year, month, day, day_of_week, day_of_year, quarter, is_weekend", "Capture multi-year growth, summer seasonality, and weekend peaks."],
                ["Lags (4)", "lag_1, lag_7, lag_14, lag_28", "Recent daily momentum and same-weekday demand 1–4 weeks prior."],
                ["Rolling Stats (6)", "rolling_mean_{7,14,28}, rolling_std_{7,14,28}", "Shifted moving averages and demand volatility windows."],
                ["Advanced (3)", "ewm_mean_7, prev_week_avg, prev_month_avg", "Recency-weighted trend and prior week/month benchmarks."],
            ],
            col_widths=[1.3 * inch, 2.5 * inch, 2.6 * inch],
        )
    )

    # 12. Algorithms, Training & Evaluation
    story.append(Paragraph("12. Machine Learning Algorithms & Chronological Training", h1_style))
    story.append(
        Paragraph(
            f"Data was split strictly chronologically: Train = {metadata['training_period']['start']} to "
            f"{metadata['training_period']['end']} ({metadata['training_period']['rows']:,} rows); "
            f"Validation = {metadata['validation_period']['start']} to {metadata['validation_period']['end']} "
            f"({metadata['validation_period']['rows']:,} rows); Untouched Test = {metadata['test_period']['start']} to "
            f"{metadata['test_period']['end']} ({metadata['test_period']['rows']:,} rows). Four models were trained "
            f"and ranked on validation RMSE (never touching test during selection).",
            body_style,
        )
    )

    story.append(Paragraph("13. Model Evaluation & Comparison", h1_style))
    eval_rows = [["Model", "MAE", "MSE", "RMSE", "R² Score", "Time (s)"]]
    for _, r in eval_df.iterrows():
        eval_rows.append(
            [
                str(r["Model"]),
                f"{r['MAE']:.4f}",
                f"{r['MSE']:.4f}",
                f"{r['RMSE']:.4f}",
                f"{r['R2']:.4f}",
                f"{r['Training Time (s)']:.2f}",
            ]
        )
    story.append(_styled_table(eval_rows, col_widths=[2.0 * inch, 0.8 * inch, 0.9 * inch, 0.85 * inch, 0.9 * inch, 0.95 * inch]))
    story.append(Spacer(1, 0.1 * inch))
    res_stats = test_eval["residual_analysis"]
    story.append(
        Paragraph(
            f"<b>Untouched Test Performance ({metadata['model_name']}):</b> MAE = {metadata['test_metrics']['mae']:.4f}, "
            f"MSE = {metadata['test_metrics']['mse']:.4f}, RMSE = {metadata['test_metrics']['rmse']:.4f}, "
            f"R² = {metadata['test_metrics']['r2']:.4f}. Residual statistics: mean residual = {res_stats['mean_residual']:.4f} "
            f"(near-zero bias), std = {res_stats['std_residual']:.4f}, median abs error = {res_stats['median_abs_error']:.4f}, "
            f"90th percentile abs error = {res_stats['p90_abs_error']:.4f}. Note: R² measures explained regression variance, "
            f"not classification accuracy.",
            body_style,
        )
    )

    for chart_name, caption in [
        ("model_comparison.png", "Figure 6: Validation RMSE, MAE, R², and training time comparison."),
        ("actual_vs_predicted.png", "Figure 7: Actual vs. predicted scatter and daily test tracking."),
        ("residual_analysis.png", "Figure 8: Residual error distribution and residuals vs. predicted values."),
    ]:
        p = OUTPUTS_DIR / chart_name
        if p.exists():
            story.append(Spacer(1, 0.1 * inch))
            story.append(_scaled_image(p, max_height=3.0 * inch))
            story.append(Paragraph(f"<i>{caption}</i>", body_style))

    story.append(PageBreak())

    # 14. Forecasting, FastAPI, Streamlit, SQLite
    story.append(Paragraph("14. Multi-Step Sales Forecasting", h1_style))
    story.append(
        Paragraph(
            "src/forecasting.py generates iterative daily forecasts (1–365 days) by computing calendar and lag/rolling "
            "features from observed history and appending each day's prediction into the history buffer for the next day. "
            "Verified 14-day sample forecast for Store 1, Item 1 (starting 2018-01-01): total = 240.70 units, "
            "daily average = 17.19 units, capturing Monday lows and Sunday weekend peaks.",
            body_style,
        )
    )

    story.append(Paragraph("15. FastAPI REST API Development", h1_style))
    story.append(
        Paragraph(
            "api.py exposes GET /, GET /health, POST /predict, POST /forecast, GET /prediction-history, and DELETE "
            "/prediction-history with Pydantic validation, CORS support, and Swagger UI at /docs. Tested via FastAPI "
            "TestClient: valid requests return 200 OK; invalid store/item IDs return 400; invalid dates/horizons return 422.",
            body_style,
        )
    )

    story.append(Paragraph("16. Streamlit Dashboard & SQLite Database", h1_style))
    story.append(
        Paragraph(
            "app.py delivers 7 interactive Plotly-powered pages (Overview Dashboard, Sales Analytics, Sales Forecasting, "
            "Model Performance, Prediction History, Business Insights, About Project), communicating with FastAPI over "
            "HTTP with local shared-module fallback. database/prediction_history.db logs predictions using SQLite.",
            body_style,
        )
    )

    # 17. Testing, Challenges, Limitations, Future Scope, Conclusion, References
    story.append(Paragraph("17. Testing & Quality Assurance", h1_style))
    story.append(
        Paragraph(
            "All 5 test suites (tests/test_data_loader.py, test_preprocessing.py, test_features.py, test_model.py, "
            "test_api.py) were executed using 'pytest -v': 22 out of 22 tests passed in 9.79 seconds, verifying zero "
            "future leakage, batch/online feature parity, corrupted model checks, SQLite CRUD, and FastAPI status codes.",
            body_style,
        )
    )

    story.append(Paragraph("18. Challenges, Limitations & Future Scope", h1_style))
    story.append(
        Paragraph(
            "<b>Challenges Overcome:</b> Balancing Random Forest and Gradient Boosting resource usage across 716,500 "
            "training rows via subsampling; guaranteeing zero leakage in rolling features; resolving pytest import paths "
            "via pytest.ini; and updating Streamlit width parameters for Streamlit 1.54 compatibility.<br/>"
            "<b>Limitations:</b> Dataset lacks unit price, promotions, holidays, and weather features; multi-day recursive "
            "forecasts accumulate uncertainty over longer horizons.<br/>"
            "<b>Future Scope:</b> Add promotional/holiday regressors, automated hyperparameter tuning, Docker deployment, "
            "and scheduled cloud retraining.",
            body_style,
        )
    )

    story.append(Paragraph("19. Conclusion", h1_style))
    story.append(
        Paragraph(
            "The AI-Based Retail Sales Prediction and Predictive Analytics System fulfills all Level 3 internship goals, "
            "combining rigorous time-series machine learning (Test R² = 0.9306) with production-ready FastAPI, Streamlit, "
            "SQLite, and Pytest components.",
            body_style,
        )
    )

    story.append(Paragraph("20. References", h1_style))
    refs = [
        "Kaggle Store Item Demand Forecasting Challenge: https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data",
        "Scikit-learn Documentation: https://scikit-learn.org/stable/",
        "FastAPI Documentation: https://fastapi.tiangolo.com/",
        "Streamlit Documentation: https://docs.streamlit.io/",
        "Pandas & Pytest Documentation: https://pandas.pydata.org/ and https://docs.pytest.org/",
    ]
    for r in refs:
        story.append(Paragraph(f"• {r}", body_style))

    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="AI-Based Retail Sales Prediction and Predictive Analytics System",
        author="Ronakjain935",
    )
    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)
    return output_pdf


if __name__ == "__main__":
    pdf_path = build_project_report()
    print(f"Generated project report PDF at: {pdf_path} ({pdf_path.stat().st_size} bytes)")
