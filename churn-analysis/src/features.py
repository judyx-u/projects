"""Очищення та інженерія ознак — спільні для навчання, API та дашборду."""
import re

import numpy as np
import pandas as pd

TARGET = "Churn"
ID_COL = "customerID"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]

# Допустимі значення категоріальних полів (порядок фіксує набір one-hot стовпців)
CATEGORIES = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
}
RAW_FEATURES = list(CATEGORIES) + NUMERIC
PROTECTION = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
EXTRAS = PROTECTION + ["StreamingTV", "StreamingMovies", "MultipleLines"]
ENGINEERED = ["avg_charge", "charge_delta", "n_services", "n_protection", "is_new", "auto_pay"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # У нових клієнтів (tenure = 0) TotalCharges порожній
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"].astype(float) * df["tenure"].astype(float))
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    for col in NUMERIC:
        df[col] = df[col].astype(float)
    if TARGET in df.columns and not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def validate(record: dict):
    """Повертає текст помилки або None."""
    missing = [f for f in RAW_FEATURES if f not in record]
    if missing:
        return f"Відсутні поля: {', '.join(missing)}"
    for col in NUMERIC:
        try:
            if float(record[col] if record[col] not in ("", " ", None) else 0) < 0:
                return f"Поле '{col}' не може бути від'ємним"
        except (TypeError, ValueError):
            return f"Поле '{col}' має бути числом"
    for col, allowed in CATEGORIES.items():
        value = record[col]
        if col == "SeniorCitizen":
            try:
                value = int(value)
            except (TypeError, ValueError):
                pass
        if value not in allowed:
            return f"Поле '{col}': недопустиме значення '{record[col]}'. Можливі: {allowed}"
    return None


def _safe(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Перетворює очищені сирі дані на числову матрицю ознак."""
    df = clean(df)
    out = df[NUMERIC].copy()
    out["avg_charge"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    out["charge_delta"] = df["MonthlyCharges"] - out["avg_charge"]  # тариф зріс відносно середнього?
    out["n_services"] = (df[EXTRAS] == "Yes").sum(axis=1) + (df["PhoneService"] == "Yes") + (df["InternetService"] != "No")
    out["n_protection"] = (df[PROTECTION] == "Yes").sum(axis=1)
    out["is_new"] = (df["tenure"] <= 6).astype(int)
    out["auto_pay"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    for col, cats in CATEGORIES.items():
        values = df[col]
        if len(cats) == 2:
            out[f"{col}__{_safe(cats[1])}"] = (values == cats[1]).astype(int)
        else:
            for cat in cats:
                out[f"{col}__{_safe(cat)}"] = (values == cat).astype(int)
    return out.astype(float)


def source_of(feature: str) -> str:
    """Вихідне поле для one-hot стовпця: 'Contract__One_year' -> 'Contract'."""
    return feature.split("__")[0]
