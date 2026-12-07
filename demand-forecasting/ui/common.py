"""Спільні дані, підписи та виклики API для сторінок Streamlit."""
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
API_URL = os.getenv("API_URL", "http://localhost:5001")
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))

LEVELS = {"total": "Уся мережа", "family": "Категорія товарів", "store": "Магазин"}
MODEL_LABELS = {"naive": "Сезонний наївний", "prophet": "Prophet", "lgbm": "LightGBM", "hybrid": "Prophet + LightGBM"}
SCENARIO_LABELS = {"promo_50": "−50%", "promo_75": "−25%", "base": "За планом", "promo_125": "+25%",
                   "promo_150": "+50%", "promo_200": "+100%"}
WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Нд"]
MONTHS = ["Січ", "Лют", "Бер", "Кві", "Тра", "Чер", "Лип", "Сер", "Вер", "Жов", "Лис", "Гру"]

FAMILIES = {
    "AUTOMOTIVE": "Автотовари", "BABY CARE": "Догляд за дітьми", "BEAUTY": "Краса", "BEVERAGES": "Напої",
    "BOOKS": "Книги", "BREAD/BAKERY": "Хліб і випічка", "CELEBRATION": "Товари для свят", "CLEANING": "Прибирання",
    "DAIRY": "Молочні продукти", "DELI": "Делікатеси", "EGGS": "Яйця", "FROZEN FOODS": "Заморожені продукти",
    "GROCERY I": "Бакалія I", "GROCERY II": "Бакалія II", "HARDWARE": "Господарські товари",
    "HOME AND KITCHEN I": "Дім і кухня I", "HOME AND KITCHEN II": "Дім і кухня II",
    "HOME APPLIANCES": "Побутова техніка", "HOME CARE": "Догляд за домом", "LADIESWEAR": "Жіночий одяг",
    "LAWN AND GARDEN": "Сад і город", "LINGERIE": "Білизна", "LIQUOR,WINE,BEER": "Алкоголь",
    "MAGAZINES": "Журнали", "MEATS": "М'ясо", "PERSONAL CARE": "Особиста гігієна", "PET SUPPLIES": "Зоотовари",
    "PLAYERS AND ELECTRONICS": "Електроніка", "POULTRY": "Птиця", "PREPARED FOODS": "Готові страви",
    "PRODUCE": "Овочі та фрукти", "SCHOOL AND OFFICE SUPPLIES": "Канцтовари", "SEAFOOD": "Морепродукти",
}


def label(name: str) -> str:
    return FAMILIES.get(name, name)


def num(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def compact(value: float) -> str:
    if abs(value) >= 1e6:
        return f"{value / 1e6:.2f} млн"
    if abs(value) >= 1e3:
        return f"{value / 1e3:.1f} тис."
    return f"{value:.0f}"


@st.cache_data(show_spinner="Завантажуємо історію продажів…")
def load_series() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "series.csv", parse_dates=["date"])
    df["label"] = df["name"].map(label)
    return df


@st.cache_data
def load_calendar() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "calendar.csv", parse_dates=["date"]).fillna({"holiday_name": ""})


@st.cache_data
def load_stores() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "stores.csv")


@st.cache_data
def load_report(name: str) -> pd.DataFrame:
    df = pd.read_csv(REPORTS_DIR / name)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def series_names(level: str) -> list:
    """Назви рядів рівня, впорядковані за обсягом продажів."""
    s = load_series()
    part = s[s["level"] == level]
    if level == "store":
        return sorted(part["name"].unique(), key=lambda n: int(n.split()[-1]))
    return list(part.groupby("name")["sales"].sum().sort_values(ascending=False).index)


def api_health():
    try:
        return requests.get(f"{API_URL}/health", timeout=2).json()
    except requests.RequestException:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def api_forecast(level: str, name: str, horizon: int, scenario: str, history_days: int = 120) -> dict:
    resp = requests.get(
        f"{API_URL}/forecast", timeout=15,
        params={"level": level, "name": name, "horizon": horizon, "scenario": scenario, "history_days": history_days},
    )
    body = resp.json()
    if not resp.ok:
        raise ValueError(body.get("error", "Помилка API"))
    return body
