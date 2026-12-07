import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import app  # noqa: E402

AT_RISK = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 3,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 94.0, "TotalCharges": 282.0,
}
LOYAL = {
    **AT_RISK, "tenure": 60, "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
    "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Two year", "PaymentMethod": "Bank transfer (automatic)", "Partner": "Yes",
    "MonthlyCharges": 65.0, "TotalCharges": 3900.0,
}


@pytest.fixture
def client():
    return app.test_client()


def test_health(client):
    assert client.get("/health").json["status"] == "ok"


def test_predict_at_risk(client):
    body = client.post("/predict", json=AT_RISK).json
    assert body["churn_probability"] > 0.6
    assert body["risk_level"] in ("medium", "high")
    assert body["factors"] and body["recommendations"]
    assert any("контракт" in r["text"] for r in body["recommendations"])


def test_loyal_is_safer(client):
    risky = client.post("/predict", json=AT_RISK).json["churn_probability"]
    loyal = client.post("/predict", json=LOYAL).json
    assert loyal["churn_probability"] < 0.15 < risky
    assert loyal["risk_level"] == "low"


def test_missing_field(client):
    resp = client.post("/predict", json={"tenure": 3})
    assert resp.status_code == 400
    assert "Відсутні поля" in resp.json["error"]


def test_bad_category(client):
    resp = client.post("/predict", json={**AT_RISK, "Contract": "Forever"})
    assert resp.status_code == 400


def test_blank_total_charges(client):
    # У вихідному датасеті TotalCharges порожній для нових клієнтів
    resp = client.post("/predict", json={**AT_RISK, "tenure": 0, "TotalCharges": " "})
    assert resp.status_code == 200


def test_batch(client):
    body = client.post("/predict/batch", json=[{**AT_RISK, "customerID": "A"}, {**LOYAL, "customerID": "B"}]).json
    assert body["count"] == 2
    assert [p["customerID"] for p in body["predictions"]] == ["A", "B"]
