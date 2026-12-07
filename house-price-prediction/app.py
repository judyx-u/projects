"""Flask API для миттєвої оцінки вартості житлової нерухомості (розділ 6.5 програми)."""
import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from src.features import RAW_FEATURES, engineer_features

MODELS_DIR = Path(__file__).parent / "models"

app = Flask(__name__)

price_model = joblib.load(MODELS_DIR / "house_price_model.pkl")
scaler = joblib.load(MODELS_DIR / "scaler.pkl")
with open(MODELS_DIR / "model_info.json", encoding="utf-8") as f:
    model_info = json.load(f)

PRICE_UNIT = 100_000  # цільова змінна в датасеті — x$100 000


def validate(record: dict):
    missing = [f for f in RAW_FEATURES if f not in record]
    if missing:
        return f"Відсутні поля: {', '.join(missing)}"
    for f in RAW_FEATURES:
        try:
            float(record[f])
        except (TypeError, ValueError):
            return f"Поле '{f}' має бути числом"
    if float(record["AveRooms"]) <= 0 or float(record["AveOccup"]) <= 0:
        return "AveRooms та AveOccup мають бути > 0"
    return None


def predict_records(records: list) -> list:
    features = scaler.transform(engineer_features(pd.DataFrame(records)))
    preds = price_model.predict(features) * PRICE_UNIT
    # Діапазон ±5% — цільова точність POC з програми (5-7% від ринкової вартості)
    return [
        {
            "predicted_price": round(float(p), 2),
            "price_range": {"min": round(float(p * 0.95), 2), "max": round(float(p * 1.05), 2)},
            "currency": "USD",
        }
        for p in preds
    ]


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": model_info["best_model"]})


@app.get("/model/info")
def info():
    return jsonify(model_info)


@app.post("/predict/price")
def predict_house_price():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Очікується JSON-об'єкт"}), 400
    if error := validate(data):
        return jsonify({"error": error, "required_fields": RAW_FEATURES}), 400
    return jsonify(predict_records([data])[0])


@app.post("/predict/batch")
def predict_batch():
    data = request.get_json(silent=True)
    if not isinstance(data, list) or not data:
        return jsonify({"error": "Очікується непорожній JSON-масив об'єктів"}), 400
    for i, record in enumerate(data):
        if not isinstance(record, dict):
            return jsonify({"error": f"Запис {i}: очікується об'єкт"}), 400
        if error := validate(record):
            return jsonify({"error": f"Запис {i}: {error}"}), 400
    return jsonify({"predictions": predict_records(data)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
