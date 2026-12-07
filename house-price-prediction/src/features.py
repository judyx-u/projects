"""Інженерія ознак — спільна для навчання (train.py) і API (app.py)."""
import numpy as np
import pandas as pd

# Вхідні ознаки датасету California Housing (одиниця — квартал переписного району)
RAW_FEATURES = [
    "MedInc",      # медіанний дохід домогосподарства, x$10 000
    "HouseAge",    # медіанний вік будинків, роки
    "AveRooms",    # середня кількість кімнат на домогосподарство
    "AveBedrms",   # середня кількість спалень на домогосподарство
    "Population",  # населення кварталу
    "AveOccup",    # середня кількість мешканців на домогосподарство
    "Latitude",
    "Longitude",
]

TARGET = "MedHouseVal"  # медіанна вартість будинку, x$100 000

# Ключові економічні центри Каліфорнії (локаційні ознаки)
CITY_CENTERS = {
    "dist_la": (34.05, -118.24),
    "dist_sf": (37.77, -122.42),
    "dist_sd": (32.72, -117.16),
    "dist_sj": (37.34, -121.89),
}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Додає структурні та локаційні ознаки. Повертає новий DataFrame."""
    df = df[RAW_FEATURES].astype(float).copy()

    # Структурні характеристики
    df["rooms_per_person"] = df["AveRooms"] / df["AveOccup"]
    df["bedroom_ratio"] = df["AveBedrms"] / df["AveRooms"]
    df["income_per_room"] = df["MedInc"] / df["AveRooms"]
    df["log_population"] = np.log1p(df["Population"])

    # Локаційні характеристики
    for name, (lat, lon) in CITY_CENTERS.items():
        df[name] = haversine_km(df["Latitude"], df["Longitude"], lat, lon)
    df["dist_nearest_city"] = df[list(CITY_CENTERS)].min(axis=1)
    # Повернуті координати допомагають деревам ловити діагональні межі (узбережжя)
    df["rot_45_x"] = df["Latitude"] + df["Longitude"]
    df["rot_45_y"] = df["Latitude"] - df["Longitude"]

    return df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
