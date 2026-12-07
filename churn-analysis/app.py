"""Flask API: оцінка ризику відтоку клієнта з поясненням і рекомендаціями з утримання."""
import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from src.ensemble import explain
from src.features import ID_COL, RAW_FEATURES, engineer_features, validate
from src.recommend import recommend, risk_level

MODELS_DIR = Path(__file__).parent / "models"
MAX_BATCH = 20_000

app = Flask(__name__)

bundle = joblib.load(MODELS_DIR / "churn_model.pkl")
model, explainer, feature_names = bundle["model"], bundle["explainer"], bundle["feature_names"]
with open(MODELS_DIR / "model_info.json", encoding="utf-8") as f:
    model_info = json.load(f)


def score(records: list, with_factors: bool) -> list:
    raw = pd.DataFrame(records)
    X = engineer_features(raw[RAW_FEATURES])[feature_names]
    proba = model.predict_proba(X)[:, 1]
    contrib = explain(explainer, X)
    out = []
    for i, record in enumerate(records):
        p = float(proba[i])
        c = contrib.iloc[i]
        item = {
            "churn_probability": round(p, 4),
            "risk_level": risk_level(p),
            "will_churn": bool(p >= model_info["threshold"]),
            # Очікувана втрата виручки за рік: імовірність відтоку x річний платіж
            "expected_annual_loss": round(p * float(record["MonthlyCharges"]) * 12, 2),
            "recommendations": recommend(record, c.to_dict(), model_info["price_q75"]),
        }
        if ID_COL in record:
            item[ID_COL] = record[ID_COL]
        if with_factors:
            top = c.reindex(c.abs().sort_values(ascending=False).index).head(8)
            item["factors"] = [
                {"feature": f, "value": record.get(f), "impact": round(float(v), 4)} for f, v in top.items()
            ]
        out.append(item)
    return out


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": model_info["best_model"]})


@app.get("/model/info")
def info():
    return jsonify(model_info)


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Очікується JSON-об'єкт"}), 400
    if error := validate(data):
        return jsonify({"error": error, "required_fields": RAW_FEATURES}), 400
    return jsonify(score([data], with_factors=True)[0])


@app.post("/predict/batch")
def predict_batch():
    data = request.get_json(silent=True)
    if not isinstance(data, list) or not data:
        return jsonify({"error": "Очікується непорожній JSON-масив об'єктів"}), 400
    if len(data) > MAX_BATCH:
        return jsonify({"error": f"Забагато записів: максимум {MAX_BATCH}"}), 400
    for i, record in enumerate(data):
        if not isinstance(record, dict):
            return jsonify({"error": f"Запис {i}: очікується об'єкт"}), 400
        if error := validate(record):
            return jsonify({"error": f"Запис {i}: {error}"}), 400
    results = score(data, with_factors=False)
    high = sum(r["risk_level"] == "high" for r in results)
    return jsonify({"count": len(results), "high_risk": high, "predictions": results})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002)
