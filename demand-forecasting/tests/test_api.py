import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import app  # noqa: E402


@pytest.fixture
def client():
    return app.test_client()


def test_health(client):
    assert client.get("/health").json["status"] == "ok"


def test_series(client):
    body = client.get("/series").json
    assert body["total"] == ["Уся мережа"]
    assert len(body["family"]) == 33 and len(body["store"]) == 54


def test_forecast_default(client):
    body = client.get("/forecast").json
    assert len(body["forecast"]) == 16
    for row in body["forecast"]:
        assert row["lower"] <= row["forecast"] <= row["upper"]
    assert body["summary"]["recommended_stock"] >= body["summary"]["total_forecast"] > 0


def test_forecast_family_horizon(client):
    body = client.get("/forecast", query_string={"level": "family", "name": "BEVERAGES", "horizon": 7}).json
    assert len(body["forecast"]) == 7 and body["history"]


def test_more_promo_does_not_reduce_demand(client):
    q = {"level": "family", "name": "GROCERY I"}
    low = client.get("/forecast", query_string={**q, "scenario": "promo_50"}).json["summary"]["total_forecast"]
    base = client.get("/forecast", query_string=q).json["summary"]["total_forecast"]
    high = client.get("/forecast", query_string={**q, "scenario": "promo_200"}).json["summary"]["total_forecast"]
    assert low <= base <= high


def test_unknown_series(client):
    assert client.get("/forecast", query_string={"level": "family", "name": "UNICORNS"}).status_code == 404


def test_bad_horizon(client):
    assert client.get("/forecast", query_string={"horizon": 99}).status_code == 400
    assert client.get("/forecast", query_string={"horizon": "abc"}).status_code == 400
