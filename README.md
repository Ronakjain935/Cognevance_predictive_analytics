# AI-Based Retail Sales Prediction and Predictive Analytics System

**Cognevance Technologies — Level 3 Advanced AI/ML Internship Project**  
**Author:** [Ronakjain935](https://github.com/Ronakjain935) | **Repository:** `cognevance_predictive_analytics`

---

## 1. Project Overview

The **AI-Based Retail Sales Prediction and Predictive Analytics System** is an end-to-end machine learning and web deployment solution built to analyze multi-year retail demand, uncover store/item seasonality, compare multiple regression algorithms using strict chronological validation, generate leakage-free multi-day sales forecasts, and serve predictions through a **FastAPI REST API** and an interactive **Streamlit Dashboard** backed by **SQLite** prediction history.

---

## 2. Problem Statement

Retail chains managing multiple stores and dozens of products face two costly inventory problems:
- **Stockouts** during seasonal and weekend demand surges cause lost revenue and dissatisfied customers.
- **Overstocking** during low-demand months ties up working capital and increases storage costs.

Manual spreadsheet estimation cannot scale across **500 store-item combinations** or capture overlapping multi-year growth, weekly shopping cycles, and recent demand momentum. An automated predictive analytics pipeline is required to forecast daily unit sales accurately and expose insights to decision-makers in real time.

---

## 3. Project Objectives

1. Load, validate, and clean historical retail sales data (`913,000` records across `2013–2017`).
2. Perform comprehensive Exploratory Data Analysis (EDA) across daily, monthly, yearly, store, item, and weekday patterns.
3. Engineer 22 leakage-free temporal, lag, rolling, and exponentially weighted features.
4. Train and compare four regression models (`Linear Regression`, `Decision Tree Regressor`, `Random Forest Regressor`, `Gradient Boosting Regressor`) using chronological train/validation/test splits.
5. Evaluate the selected best model on an untouched test period using MAE, MSE, RMSE, and R² Score.
6. Implement iterative multi-step future forecasting without future data leakage.
7. Deploy predictions via a **FastAPI** REST API (`/`, `/health`, `/predict`, `/forecast`, `/prediction-history`) and an interactive 7-page **Streamlit** dashboard.
8. Persist forecast logs in **SQLite** and verify system reliability with **Pytest**.

---

## 4. Dataset Description & Source

- **Source:** [Kaggle – Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data)
- **Primary Training File:** `dataset/train.csv`
- **Dimensions:** `913,000` rows × `4` columns (`date`, `store`, `item`, `sales`)
- **Date Range:** `2013-01-01` to `2017-12-31` (`1,826` days)
- **Scope:** `10` stores (`1–10`) × `50` items (`1–50`)
- **Total Units Sold:** `47,704,512` (mean `52.25` units/record, min `0`, max `231`)
- **Data Quality:** `0` missing values and `0` duplicate records.

---

## 5. Technology Stack

- **Programming Language:** Python 3.14
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Machine Learning & Serialization:** Scikit-learn, Joblib
- **Backend API:** FastAPI, Uvicorn, Pydantic
- **Frontend Dashboard:** Streamlit, Requests
- **Database:** SQLite (`sqlite3`)
- **Testing & Configuration:** Pytest, HTTPX, python-dotenv
- **Version Control:** Git, GitHub

---

## 6. Project Architecture

```text
             Historical Sales Dataset (dataset/train.csv)
                       |
                       v
               Data Loading (src/data_loader.py)
                       |
                       v
             Data Preprocessing (src/preprocessing.py)
                       |
                       v
           Exploratory Data Analysis (src/eda.py)
                       |
                       v
             Feature Engineering (src/feature_engineering.py)
                       |
                       v
              Model Training (src/train.py)
                       |
                       v
              Model Evaluation (src/evaluate.py)
                       |
                       v
             Best Model Selection (Validation RMSE)
                       |
                       v
                Model Saving (models/best_model.joblib)
                       |
             +---------+---------+
             |                   |
             v                   v
      FastAPI (api.py)     Streamlit (app.py)
             |                   |
             +---------+---------+
                       |
                       v
          Sales Forecasting (src/predict.py & src/forecasting.py)
                       |
                       v
       Prediction History (SQLite: database/prediction_history.db)
```

---

## 7. Folder Structure

```text
cognevance_predictive_analytics/
├── app.py                     # 7-page interactive Streamlit dashboard
├── api.py                     # FastAPI REST API server
├── pytest.ini                 # Pytest path configuration
├── requirements.txt           # Project Python dependencies
├── README.md                  # Documentation
├── .gitignore                 # Excludes venv, cache, DB, raw datasets
├── .env.example               # Environment configuration template
│
├── dataset/                   # Raw Kaggle CSV files (local)
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py              # Paths, schema, split dates, lag settings
│   ├── data_loader.py         # CSV detection and schema validation
│   ├── preprocessing.py       # Cleaning, sorting, and export to outputs/
│   ├── eda.py                 # Summary stats, insights, and PNG charts
│   ├── feature_engineering.py # 22 leakage-free calendar/lag/rolling features
│   ├── train.py               # Chronological split & 4-model comparison
│   ├── evaluate.py            # Untouched test metrics & residual plots
│   ├── predict.py             # Safe model loading & single-day prediction
│   ├── forecasting.py         # Iterative multi-step forecasting
│   └── utils.py               # Logging, JSON I/O, and SQLite DB helpers
├── models/                    # Saved best_model.joblib, metadata & feature JSONs
├── outputs/                   # Charts, evaluation CSV, and EDA summary JSON
├── database/                  # SQLite prediction_history.db
├── tests/                     # 22 automated Pytest unit & integration tests
├── reports/                   # Final internship project report PDF
└── screenshots/               # Application and Swagger UI screenshots
```

---

## 8. Installation Guide (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/Ronakjain935/cognevance_predictive_analytics.git
cd cognevance_predictive_analytics

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

Place `train.csv` inside the `dataset/` directory before running the pipeline.

---

## 9. Preprocessing, EDA, Training & Evaluation Instructions

Run each stage from the `cognevance_predictive_analytics/` root directory:

```powershell
# Step 1: Data loading, validation, and cleaning -> outputs/cleaned_data.csv
python -m src.preprocessing

# Step 2: Exploratory Data Analysis -> outputs/*.png and outputs/eda_summary.json
python -m src.eda

# Step 3: Chronological model training & selection -> models/best_model.joblib
python -m src.train

# Step 4: Untouched test evaluation & residual charts
python -m src.evaluate

# Step 5: Run automated tests (22 tests)
pytest -v
```

---

## 10. Evaluation Results

Models were trained on `2013-01-29` to `2016-12-31` (`716,500` rows) and compared on the chronological validation period `2017-01-01` to `2017-06-30` (`90,500` rows):

| Model | MAE | MSE | RMSE | R² Score | Training Time (s) |
|---|---:|---:|---:|---:|---:|
| **Random Forest Regressor** | **6.1039** | **63.2951** | **7.9558** | **0.9326** | 89.72 |
| Gradient Boosting Regressor | 6.1570 | 64.3079 | 8.0192 | 0.9315 | 107.31 |
| Decision Tree Regressor | 6.3144 | 68.2379 | 8.2606 | 0.9273 | 12.23 |
| Linear Regression | 6.6204 | 74.2054 | 8.6143 | 0.9210 | 2.13 |

**Untouched Test Period (`2017-07-01` to `2017-12-31`, `92,000` rows) — Random Forest Regressor:**
- **MAE:** `6.5115` | **MSE:** `72.0793` | **RMSE:** `8.4900` | **R² Score:** `0.9306`
- **Mean Residual:** `-0.0716` units | **Median Absolute Error:** `5.1904` units

---

## 11. Running FastAPI & Streamlit

Open two PowerShell terminals inside `cognevance_predictive_analytics/`:

```powershell
# Terminal 1: Start FastAPI backend
uvicorn api:app --reload
```
- Swagger API Docs: `http://127.0.0.1:8000/docs`

```powershell
# Terminal 2: Start Streamlit dashboard
streamlit run app.py
```
- Dashboard URL: `http://localhost:8501`

---

## 12. API Usage Examples

### `GET /health`
```json
{
  "status": "healthy",
  "api_available": true,
  "model_available": true,
  "model_name": "Random Forest Regressor",
  "database_available": true
}
```

### `POST /predict`
**Request:**
```json
{
  "store_id": 1,
  "item_id": 1,
  "prediction_date": "2018-01-01"
}
```
**Response:**
```json
{
  "prediction_id": 1,
  "store_id": 1,
  "item_id": 1,
  "prediction_date": "2018-01-01",
  "predicted_sales": 13.97,
  "model_name": "Random Forest Regressor",
  "history_source": "stored_history",
  "note": "Predicted sales are statistical estimates, not guaranteed actual demand."
}
```

### `POST /forecast`
**Request:**
```json
{
  "store_id": 1,
  "item_id": 1,
  "start_date": "2018-01-01",
  "horizon_days": 7
}
```

---

## 13. Visual Outputs & Screenshots

Generated analytical charts are stored in `outputs/`:
- `outputs/sales_analysis.png`
- `outputs/monthly_sales.png`
- `outputs/store_sales.png`
- `outputs/item_sales.png`
- `outputs/store_item_heatmap.png`
- `outputs/model_comparison.png`
- `outputs/actual_vs_predicted.png`
- `outputs/residual_analysis.png`

Live application and Swagger UI screenshots are placed in `screenshots/`.

---

## 14. Limitations & Future Improvements

**Limitations:**
- The dataset does not include unit price, promotional discounts, stockout events, holidays, or weather features.
- Multi-step recursive predictions accumulate uncertainty over longer forecast horizons because future lags rely on prior predictions.

**Future Improvements:**
- Integrate promotional calendars, holiday flags, and external economic features.
- Add hyperparameter tuning (e.g., Optuna) and gradient boosting libraries (XGBoost / LightGBM).
- Containerize FastAPI and Streamlit with Docker and configure automated cloud CI/CD pipelines.

---

## 15. Conclusion

This project delivers a complete, tested, and production-structured predictive analytics workflow—from raw retail data validation and leakage-free time-series feature engineering to model selection, REST API deployment, SQLite logging, and interactive business visualization.
