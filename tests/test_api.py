"""Integration tests for FastAPI REST endpoints and input validation."""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import api
from src.utils import (
    check_database_health,
    clear_prediction_history,
    get_prediction_history,
    init_prediction_db,
    save_forecast_batch,
    save_prediction_record,
)


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a FastAPI TestClient wired to an isolated temporary SQLite database."""
    test_db = tmp_path / "api_test_history.db"
    monkeypatch.setattr(api, "init_prediction_db", lambda: init_prediction_db(test_db))
    monkeypatch.setattr(api, "check_database_health", lambda: check_database_health(test_db))
    monkeypatch.setattr(
        api,
        "save_prediction_record",
        lambda **kwargs: save_prediction_record(**kwargs, db_path=test_db),
    )
    monkeypatch.setattr(
        api,
        "save_forecast_batch",
        lambda **kwargs: save_forecast_batch(**kwargs, db_path=test_db),
    )
    monkeypatch.setattr(
        api,
        "get_prediction_history",
        lambda **kwargs: get_prediction_history(**kwargs, db_path=test_db),
    )
    monkeypatch.setattr(
        api,
        "clear_prediction_history",
        lambda: clear_prediction_history(db_path=test_db),
    )

    with TestClient(api.app) as test_client:
        yield test_client


def test_root_and_health_endpoints(client: TestClient) -> None:
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["api_status"] == "running"

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    payload = health_resp.json()
    assert payload["status"] == "healthy"
    assert payload["model_available"] is True
    assert payload["database_available"] is True


def test_predict_and_history_endpoints(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        json={"store_id": 1, "item_id": 1, "prediction_date": "2018-01-01"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["store_id"] == 1
    assert data["item_id"] == 1
    assert data["predicted_sales"] >= 0.0

    hist_resp = client.get("/prediction-history?limit=10")
    assert hist_resp.status_code == 200
    assert hist_resp.json()["count"] == 1


def test_forecast_endpoint(client: TestClient) -> None:
    resp = client.post(
        "/forecast",
        json={"store_id": 1, "item_id": 1, "start_date": "2018-01-01", "horizon_days": 5},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["horizon_days"] == 5
    assert len(data["forecasts"]) == 5

    hist_resp = client.get("/prediction-history?limit=10")
    assert hist_resp.status_code == 200
    assert hist_resp.json()["count"] == 5


def test_invalid_api_inputs_return_400_or_422(client: TestClient) -> None:
    bad_store = client.post(
        "/predict",
        json={"store_id": 99, "item_id": 1, "prediction_date": "2018-01-01"},
    )
    assert bad_store.status_code == 400

    bad_item = client.post(
        "/predict",
        json={"store_id": 1, "item_id": 999, "prediction_date": "2018-01-01"},
    )
    assert bad_item.status_code == 400

    bad_date = client.post(
        "/predict",
        json={"store_id": 1, "item_id": 1, "prediction_date": "not-a-date"},
    )
    assert bad_date.status_code == 422

    bad_horizon = client.post(
        "/forecast",
        json={"store_id": 1, "item_id": 1, "start_date": "2018-01-01", "horizon_days": 500},
    )
    assert bad_horizon.status_code == 422
