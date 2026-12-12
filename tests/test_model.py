"""Unit tests for model loading, prediction, multi-day forecasting, and SQLite DB."""

from pathlib import Path

import pytest

from src.config import MODEL_METADATA_PATH, MODEL_PATH
from src.forecasting import generate_forecast
from src.predict import (
    load_feature_columns,
    load_model,
    load_model_metadata,
    predict_single_day,
)
from src.utils import (
    check_database_health,
    clear_prediction_history,
    get_prediction_history,
    init_prediction_db,
    save_forecast_batch,
    save_prediction_record,
)


def test_load_saved_model_and_metadata() -> None:
    model = load_model(MODEL_PATH)
    metadata = load_model_metadata(MODEL_METADATA_PATH)
    feature_cols = load_feature_columns()

    assert hasattr(model, "predict")
    assert "model_name" in metadata
    assert len(feature_cols) == 22


def test_load_missing_or_corrupted_model_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing_model.joblib")

    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_text("not a valid joblib binary", encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_model(corrupt)


def test_predict_single_day_stored_and_provided_history() -> None:
    res_stored = predict_single_day(store_id=1, item_id=1, prediction_date="2018-01-01")
    assert res_stored["predicted_sales"] >= 0.0
    assert res_stored["history_source"] == "stored_history"

    res_custom = predict_single_day(
        store_id=2,
        item_id=15,
        prediction_date="2018-01-01",
        history_sales=[50.0] * 30,
    )
    assert res_custom["predicted_sales"] >= 0.0
    assert res_custom["history_source"] == "provided"


def test_generate_forecast_multistep_and_validation() -> None:
    forecast = generate_forecast(
        store_id=1, item_id=1, start_date="2018-01-01", horizon_days=7
    )
    assert forecast["horizon_days"] == 7
    assert len(forecast["forecasts"]) == 7
    assert forecast["forecasts"][0]["date"] == "2018-01-01"
    assert forecast["forecasts"][-1]["date"] == "2018-01-07"
    assert all(day["predicted_sales"] >= 0.0 for day in forecast["forecasts"])

    with pytest.raises(ValueError, match="horizon_days"):
        generate_forecast(store_id=1, item_id=1, start_date="2018-01-01", horizon_days=0)

    with pytest.raises(ValueError, match="Invalid store_id"):
        generate_forecast(store_id=999, item_id=1, start_date="2018-01-01", horizon_days=5)


def test_sqlite_prediction_history_lifecycle(tmp_path: Path) -> None:
    db_file = tmp_path / "test_history.db"
    init_prediction_db(db_file)
    assert check_database_health(db_file) is True

    rec_id = save_prediction_record(
        store_id=1,
        item_id=1,
        forecast_date="2018-01-01",
        predicted_sales=14.5,
        forecast_method="single_day",
        db_path=db_file,
    )
    assert rec_id >= 1

    batch_count = save_forecast_batch(
        store_id=2,
        item_id=3,
        daily_forecasts=[
            {"date": "2018-01-02", "predicted_sales": 22.1},
            {"date": "2018-01-03", "predicted_sales": 24.4},
        ],
        forecast_method="multi_day",
        db_path=db_file,
    )
    assert batch_count == 2

    all_rows = get_prediction_history(limit=10, db_path=db_file)
    assert len(all_rows) == 3

    filtered = get_prediction_history(limit=10, store_id=2, db_path=db_file)
    assert len(filtered) == 2

    cleared = clear_prediction_history(db_path=db_file)
    assert cleared == 3
    assert get_prediction_history(limit=10, db_path=db_file) == []


def test_cross_version_pickle_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.predict as predict_mod

    assert predict_mod._is_cross_version_pickle_error(
        RuntimeError("cinit() takes exactly 4 positional arguments (3 given)")
    )
    assert not predict_mod._is_cross_version_pickle_error(
        RuntimeError("arbitrary unknown error")
    )

    sentinel_model = object()
    predict_mod.get_cached_model_bundle.cache_clear()
    try:
        monkeypatch.setattr(
            predict_mod,
            "load_model",
            lambda _path: (_ for _ in ()).throw(
                RuntimeError("cinit() takes exactly 4 positional arguments (3 given)")
            ),
        )
        monkeypatch.setattr(
            predict_mod,
            "_rebuild_compatible_model",
            lambda _cols: sentinel_model,
        )
        model, _, _ = predict_mod.get_cached_model_bundle()
        assert model is sentinel_model
    finally:
        predict_mod.get_cached_model_bundle.cache_clear()
