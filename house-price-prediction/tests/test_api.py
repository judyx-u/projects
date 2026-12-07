import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import app  # noqa: E402

SAMPLE = {
    "MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.98, "AveBedrms": 1.02,
    "Population": 322.0, "AveOccup": 2.56, "Latitude": 37.88, "Longitude": -122.23,
}


@pytest.fixture
def client():
    return app.test_client()


def test_health(client):
    assert client.get("/health").json["status"] == "ok"


def test_predict_price(client):
    resp = client.post("/predict/price", json=SAMPLE)
    assert resp.status_code == 200
    body = resp.json
    assert body["predicted_price"] > 0
    assert body["price_range"]["min"] < body["predicted_price"] < body["price_range"]["max"]


def test_rich_area_costs_more(client):
    poor = {**SAMPLE, "MedInc": 1.5, "Latitude": 36.7, "Longitude": -119.8}  # Фресно, низький дохід
    p_rich = client.post("/predict/price", json=SAMPLE).json["predicted_price"]
    p_poor = client.post("/predict/price", json=poor).json["predicted_price"]
    assert p_rich > p_poor


def test_missing_field(client):
    resp = client.post("/predict/price", json={"MedInc": 3})
    assert resp.status_code == 400
    assert "Відсутні поля" in resp.json["error"]


def test_bad_type(client):
    resp = client.post("/predict/price", json={**SAMPLE, "HouseAge": "old"})
    assert resp.status_code == 400


def test_batch(client):
    resp = client.post("/predict/batch", json=[SAMPLE, SAMPLE])
    assert resp.status_code == 200
    assert len(resp.json["predictions"]) == 2
