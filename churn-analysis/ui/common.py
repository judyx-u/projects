"""Спільні дані, підписи та виклики API для сторінок дашборду."""
import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import CATEGORIES, ID_COL, RAW_FEATURES, TARGET, clean  # noqa: E402
from src.recommend import HIGH_RISK, MEDIUM_RISK  # noqa: E402

API_URL = os.getenv("API_URL", "http://localhost:5002")
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))

RISK_LABELS = {"high": "Високий", "medium": "Середній", "low": "Низький"}
RISK_COLORS = {"Високий": "#E11D48", "Середній": "#F59E0B", "Низький": "#10B981"}
RISK_ORDER = ["Високий", "Середній", "Низький"]

LABELS = {
    "gender": "Стать", "SeniorCitizen": "Пенсіонер", "Partner": "Є партнер", "Dependents": "Є утриманці",
    "tenure": "Стаж клієнта, міс.", "PhoneService": "Телефонний зв'язок", "MultipleLines": "Кілька ліній",
    "InternetService": "Інтернет", "OnlineSecurity": "Онлайн-захист", "OnlineBackup": "Резервне копіювання",
    "DeviceProtection": "Захист пристроїв", "TechSupport": "Техпідтримка", "StreamingTV": "Стрімінг ТБ",
    "StreamingMovies": "Стрімінг фільмів", "Contract": "Контракт", "PaperlessBilling": "Електронний рахунок",
    "PaymentMethod": "Спосіб оплати", "MonthlyCharges": "Щомісячний платіж", "TotalCharges": "Сплачено всього",
    "avg_charge": "Середній платіж за весь час", "charge_delta": "Зміна тарифу відносно середнього",
    "n_services": "Кількість послуг", "n_protection": "Кількість захисних послуг",
    "is_new": "Новий клієнт (≤ 6 міс.)", "auto_pay": "Автоплатіж",
}
VALUES = {
    "Yes": "Так", "No": "Ні", "Female": "Жінка", "Male": "Чоловік", "No phone service": "Немає телефону",
    "No internet service": "Немає інтернету", "DSL": "DSL", "Fiber optic": "Оптоволокно",
    "Month-to-month": "Помісячний", "One year": "На рік", "Two year": "На два роки",
    "Electronic check": "Електронний чек", "Mailed check": "Чек поштою",
    "Bank transfer (automatic)": "Банківський переказ (авто)", "Credit card (automatic)": "Кредитна картка (авто)",
    0: "Ні", 1: "Так",
}
MODEL_LABELS = {
    "LogisticRegression": "Логістична регресія", "RandomForest": "Random Forest", "XGBoost": "XGBoost",
    "LightGBM": "LightGBM", "Ensemble": "Ансамбль",
}


def tr(value):
    return VALUES.get(value, value)


def money(value: float) -> str:
    return f"${value:,.0f}".replace(",", " ")


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["risk_label"] = df["risk"].map(RISK_LABELS)
    df["expected_loss"] = df["churn_proba"] * df["MonthlyCharges"] * 12
    return df


@st.cache_data(show_spinner="Завантажуємо клієнтську базу…")
def load_default() -> pd.DataFrame:
    df = pd.read_csv(REPORTS_DIR / "scored_customers.csv")
    df["recommendations"] = df["recommendations"].fillna("")
    return add_derived(df)


def customers() -> pd.DataFrame:
    """Активний набір даних: завантажений користувачем або вбудований Telco."""
    custom = st.session_state.get("custom_customers")
    return custom if custom is not None else load_default()


def is_custom() -> bool:
    return st.session_state.get("custom_customers") is not None


@st.cache_data(show_spinner="Оцінюємо клієнтів моделлю…")
def score_uploaded(content: bytes) -> pd.DataFrame:
    """Очищає завантажений CSV та оцінює клієнтів через API /predict/batch."""
    import io
    raw = clean(pd.read_csv(io.BytesIO(content)))
    missing = [c for c in RAW_FEATURES if c not in raw.columns]
    if missing:
        raise ValueError(f"У файлі бракує стовпців: {', '.join(missing)}")
    if ID_COL not in raw.columns:
        raw[ID_COL] = [f"C{i:05d}" for i in range(len(raw))]
    payload = raw[[ID_COL] + RAW_FEATURES].to_dict(orient="records")
    resp = requests.post(f"{API_URL}/predict/batch", json=payload, timeout=120)
    body = resp.json()
    if not resp.ok:
        raise ValueError(body.get("error", "Помилка API"))
    preds = body["predictions"]
    raw["churn_proba"] = [p["churn_probability"] for p in preds]
    raw["risk"] = [p["risk_level"] for p in preds]
    raw["recommendations"] = [" | ".join(r["text"] for r in p["recommendations"]) for p in preds]
    return add_derived(raw)


@st.cache_data
def load_report(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / name)


def api_health():
    try:
        return requests.get(f"{API_URL}/health", timeout=2).json()
    except requests.RequestException:
        return None


def api_predict(record: dict) -> dict:
    resp = requests.post(f"{API_URL}/predict", json=record, timeout=15)
    body = resp.json()
    if not resp.ok:
        raise ValueError(body.get("error", "Помилка API"))
    return body


def api_predict_batch(records: list) -> list:
    resp = requests.post(f"{API_URL}/predict/batch", json=records, timeout=30)
    body = resp.json()
    if not resp.ok:
        raise ValueError(body.get("error", "Помилка API"))
    return body["predictions"]


__all__ = ["CATEGORIES", "HIGH_RISK", "ID_COL", "MEDIUM_RISK", "RAW_FEATURES", "TARGET"]
