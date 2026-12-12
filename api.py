"""FastAPI REST API for retail sales prediction, multi-day forecasting, and history."""

from contextlib import asynccontextmanager
from datetime import date
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.forecasting import MAX_FORECAST_HORIZON, generate_forecast
from src.predict import get_cached_model_bundle, predict_single_day
from src.utils import (
    check_database_health,
    clear_prediction_history,
    get_logger,
    get_prediction_history,
    init_prediction_db,
    save_forecast_batch,
    save_prediction_record,
)

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite storage and warm up the ML model bundle on API startup."""
    init_prediction_db()
    try:
        _, metadata, _ = get_cached_model_bundle()
        logger.info("Loaded model '%s' on API startup.", metadata.get("model_name"))
    except Exception as exc:
        logger.warning("API started without preloaded model: %s", exc)
    yield


app = FastAPI(
    title="AI-Based Retail Sales Prediction & Predictive Analytics API",
    description=(
        "REST API developed for the Cognevance Technologies Level 3 AI/ML Internship. "
        "Provides single-day sales predictions, recursive multi-day demand forecasting, "
        "health monitoring, and SQLite prediction history."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Request & Response Schemas
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    store_id: int = Field(..., ge=1, description="Store identifier (e.g., 1 to 10)")
    item_id: int = Field(..., ge=1, description="Item identifier (e.g., 1 to 50)")
    prediction_date: date = Field(..., description="Target date in YYYY-MM-DD format")
    history_sales: Optional[list[float]] = Field(
        default=None,
        description=(
            "Optional chronological daily sales list strictly before prediction_date. "
            "If omitted, stored historical sales are used automatically."
        ),
    )

    @field_validator("history_sales")
    @classmethod
    def validate_history_sales(cls, values: Optional[list[float]]) -> Optional[list[float]]:
        if values is not None:
            if len(values) == 0:
                raise ValueError("history_sales cannot be an empty list when provided.")
            if any(v < 0 for v in values):
                raise ValueError("All history_sales values must be non-negative.")
        return values


class PredictResponse(BaseModel):
    prediction_id: int
    store_id: int
    item_id: int
    prediction_date: str
    predicted_sales: float
    model_name: str
    history_source: str
    note: str


class ForecastRequest(BaseModel):
    store_id: int = Field(..., ge=1, description="Store identifier (e.g., 1 to 10)")
    item_id: int = Field(..., ge=1, description="Item identifier (e.g., 1 to 50)")
    start_date: date = Field(..., description="Forecast start date in YYYY-MM-DD format")
    horizon_days: int = Field(
        default=30,
        ge=1,
        le=MAX_FORECAST_HORIZON,
        description=f"Number of days to forecast (1 to {MAX_FORECAST_HORIZON})",
    )


class DailyForecastItem(BaseModel):
    date: str
    predicted_sales: float


class ForecastResponse(BaseModel):
    store_id: int
    item_id: int
    start_date: str
    end_date: str
    horizon_days: int
    model_name: str
    history_points_used: int
    warning: Optional[str] = None
    total_forecast_sales: float
    average_daily_forecast: float
    forecasts: list[DailyForecastItem]
    disclaimer: str


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------


@app.get("/", tags=["General"])
def root() -> dict[str, Any]:
    """Return project metadata and API status."""
    return {
        "project_name": "AI-Based Retail Sales Prediction and Predictive Analytics System",
        "description": (
            "Cognevance Technologies Level 3 AI/ML Internship REST API for retail "
            "demand forecasting and prediction analytics."
        ),
        "api_status": "running",
        "docs_url": "/docs",
        "version": "1.0.0",
    }


@app.get("/health", tags=["Monitoring"])
def health_check() -> JSONResponse:
    """Check API, ML model, and SQLite database availability."""
    model_available = False
    model_name: Optional[str] = None
    model_error: Optional[str] = None

    try:
        _, metadata, _ = get_cached_model_bundle()
        model_available = True
        model_name = str(metadata.get("model_name", "Best Model"))
    except Exception as exc:
        model_error = str(exc)

    db_available = check_database_health()
    overall_healthy = model_available and db_available

    payload: dict[str, Any] = {
        "status": "healthy" if overall_healthy else "degraded",
        "api_available": True,
        "model_available": model_available,
        "model_name": model_name,
        "database_available": db_available,
    }
    if model_error:
        payload["model_error"] = model_error

    http_code = status.HTTP_200_OK if overall_healthy else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=http_code, content=payload)


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_sales(request: PredictRequest) -> PredictResponse:
    """Predict sales quantity for a single store, item, and date."""
    try:
        result = predict_single_day(
            store_id=request.store_id,
            item_id=request.item_id,
            prediction_date=request.prediction_date.isoformat(),
            history_sales=request.history_sales,
        )
        prediction_id = save_prediction_record(
            store_id=result["store_id"],
            item_id=result["item_id"],
            forecast_date=result["prediction_date"],
            predicted_sales=result["predicted_sales"],
            forecast_method=f"single_day ({result['model_name']})",
        )
        return PredictResponse(prediction_id=prediction_id, **result)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during /predict")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {exc}",
        ) from exc


@app.post("/forecast", response_model=ForecastResponse, tags=["Forecasting"])
def forecast_sales(request: ForecastRequest) -> ForecastResponse:
    """Generate iterative multi-day sales forecasts for a store-item combination."""
    try:
        result = generate_forecast(
            store_id=request.store_id,
            item_id=request.item_id,
            start_date=request.start_date.isoformat(),
            horizon_days=request.horizon_days,
        )
        save_forecast_batch(
            store_id=result["store_id"],
            item_id=result["item_id"],
            daily_forecasts=result["forecasts"],
            forecast_method=f"multi_day_{request.horizon_days}d ({result['model_name']})",
        )
        return ForecastResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during /forecast")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Forecasting failed: {exc}",
        ) from exc


@app.get("/prediction-history", tags=["History"])
def prediction_history(
    limit: int = Query(default=50, ge=1, le=500, description="Maximum records to return"),
    store_id: Optional[int] = Query(default=None, ge=1, description="Filter by store ID"),
    item_id: Optional[int] = Query(default=None, ge=1, description="Filter by item ID"),
) -> dict[str, Any]:
    """Return recent saved predictions from SQLite storage."""
    try:
        records = get_prediction_history(limit=limit, store_id=store_id, item_id=item_id)
        return {"count": len(records), "records": records}
    except Exception as exc:
        logger.exception("Failed to fetch prediction history")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve prediction history: {exc}",
        ) from exc


@app.delete("/prediction-history", tags=["History"])
def delete_prediction_history() -> dict[str, Any]:
    """Clear all saved prediction history records."""
    try:
        deleted = clear_prediction_history()
        return {"deleted_count": deleted, "status": "cleared"}
    except Exception as exc:
        logger.exception("Failed to clear prediction history")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to clear prediction history: {exc}",
        ) from exc
