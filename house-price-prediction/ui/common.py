"""Спільні дані, константи та виклики API для сторінок Streamlit."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import engineer_features  # noqa: E402

API_URL = os.getenv("API_URL", "http://localhost:5000")
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))
PRICE_UNIT = 100_000

# Готові приклади районів для швидкого заповнення форми
PRESETS = {
    "Сан-Франциско": dict(MedInc=8.5, HouseAge=45.0, AveRooms=4.6, AveBedrms=1.05, Population=1100.0, AveOccup=2.3, Latitude=37.77, Longitude=-122.44),
    "Пало-Альто": dict(MedInc=11.0, HouseAge=32.0, AveRooms=6.8, AveBedrms=1.05, Population=1300.0, AveOccup=2.6, Latitude=37.44, Longitude=-122.14),
    "Лос-Анджелес": dict(MedInc=4.2, HouseAge=38.0, AveRooms=4.8, AveBedrms=1.07, Population=1700.0, AveOccup=3.1, Latitude=34.05, Longitude=-118.30),
    "Сан-Дієго": dict(MedInc=5.0, HouseAge=24.0, AveRooms=5.5, AveBedrms=1.05, Population=1500.0, AveOccup=2.8, Latitude=32.80, Longitude=-117.15),
    "Сакраменто": dict(MedInc=3.5, HouseAge=30.0, AveRooms=5.4, AveBedrms=1.08, Population=1300.0, AveOccup=2.7, Latitude=38.57, Longitude=-121.47),
    "Фресно": dict(MedInc=2.4, HouseAge=33.0, AveRooms=5.2, AveBedrms=1.10, Population=1400.0, AveOccup=3.3, Latitude=36.74, Longitude=-119.79),
}

FEATURE_LABELS = {
    "MedInc": "Медіанний дохід",
    "HouseAge": "Вік будинків",
    "AveRooms": "Кімнат на домогосподарство",
    "AveBedrms": "Спалень на домогосподарство",
    "Population": "Населення кварталу",
    "AveOccup": "Мешканців на домогосподарство",
    "Latitude": "Широта",
    "Longitude": "Довгота",
    "rooms_per_person": "Кімнат на людину",
    "bedroom_ratio": "Частка спалень",
    "income_per_room": "Дохід на кімнату",
    "log_population": "log(населення)",
    "dist_la": "Відстань до Лос-Анджелеса",
    "dist_sf": "Відстань до Сан-Франциско",
    "dist_sd": "Відстань до Сан-Дієго",
    "dist_sj": "Відстань до Сан-Хосе",
    "dist_nearest_city": "Відстань до найближчого мегаполіса",
    "rot_45_x": "Координата, повернута на 45° (x)",
    "rot_45_y": "Координата, повернута на 45° (y)",
}

MODEL_LABELS = {
    "RandomForest": "Random Forest",
    "XGBoost": "XGBoost",
    "LightGBM": "LightGBM",
    "Ensemble(XGB+LGBM)": "Ансамбль XGB + LGBM",
}


def region_of(lat, lon):
    lat, lon = np.asarray(lat), np.asarray(lon)
    return np.select(
        [(lat >= 36.9) & (lat <= 38.6) & (lon <= -121.5), lat < 34.9],
        ["Затока Сан-Франциско", "Південна Каліфорнія"],
        default="Північ і центр",
    )


@st.cache_data(show_spinner="Завантажуємо дані…")
def load_housing() -> pd.DataFrame:
    df = pd.read_csv(REPORTS_DIR / "housing.csv")
    df["price"] = df["MedHouseVal"] * PRICE_UNIT
    df["income"] = df["MedInc"] * 10_000
    df["region"] = region_of(df["Latitude"], df["Longitude"])
    df["dist_city_km"] = engineer_features(df)["dist_nearest_city"]
    return df


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "test_predictions.csv")


@st.cache_data
def load_metrics() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "metrics.csv")


@st.cache_data
def load_feature_importance() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "feature_importance.csv")


def api_health():
    # Без кешу: щойно API запуститься, статус оновиться на наступному перезапуску сторінки
    try:
        return requests.get(f"{API_URL}/health", timeout=2).json()
    except requests.RequestException:
        return None


def predict(payload: dict) -> dict:
    resp = requests.post(f"{API_URL}/predict/price", json=payload, timeout=10)
    body = resp.json()
    if not resp.ok:
        raise ValueError(body.get("error", "Помилка API"))
    return body


def price_colors(prices: pd.Series, alpha=150) -> list:
    """Градієнт блакитний → жовтий → малиновий за ціною (RGBA для pydeck)."""
    t = ((prices - prices.min()) / (prices.max() - prices.min())).clip(0, 1).to_numpy()
    stops = np.array([[56, 189, 248], [250, 204, 21], [225, 29, 72]])
    low = np.where(t[:, None] < 0.5, stops[0], stops[1])
    high = np.where(t[:, None] < 0.5, stops[1], stops[2])
    local = np.where(t < 0.5, t * 2, (t - 0.5) * 2)[:, None]
    rgb = (low + (high - low) * local).astype(int).tolist()
    return [c + [alpha] for c in rgb]


def map_style() -> str:
    """Підкладка карти Carto під поточну тему застосунку."""
    return "dark" if st.context.theme.type == "dark" else "light"


def money(value: float) -> str:
    return f"${value:,.0f}".replace(",", " ")
