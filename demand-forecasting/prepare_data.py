"""
Підготовка даних для Проєкту 2.

Завантажує датасет Store Sales (Corporación Favorita, Еквадор) і агрегує його
до трьох рівнів часових рядів: уся мережа, категорії товарів, магазини.
Сирі файли (~125 МБ) кешуються поза проєктом, у проєкт потрапляють лише агрегати.
"""
import os
import urllib.request
from pathlib import Path

import pandas as pd

RAW_URL = "https://huggingface.co/datasets/t4tiana/store-sales-time-series-forecasting/resolve/main"
RAW_DIR = Path(os.getenv("DEMAND_RAW_DIR", Path.home() / ".cache" / "store-sales"))
DATA_DIR = Path(__file__).parent / "data"
START = "2015-01-01"  # старіші дані менш релевантні й уповільнюють навчання


def fetch(name: str) -> Path:
    path = RAW_DIR / name
    if not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Завантажую {name}…")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(f"{RAW_URL}/{name}", tmp)
        tmp.rename(path)
    return path


def aggregate(df: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Довгий формат: level, name, date, sales, onpromotion."""
    value_cols = [c for c in ("sales", "onpromotion") if c in df.columns]
    parts = [
        df.groupby("date")[value_cols].sum().reset_index().assign(level="total", name="Уся мережа"),
        df.groupby(["date", "family"])[value_cols].sum().reset_index()
        .rename(columns={"family": "name"}).assign(level="family"),
        df.groupby(["date", "store_nbr"])[value_cols].sum().reset_index()
        .assign(name=lambda d: "Магазин " + d["store_nbr"].astype(str), level="store")
        .drop(columns="store_nbr"),
    ]
    return pd.concat(parts, ignore_index=True)


def fill_dates(df: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Додає пропущені дні (магазини зачинені 25 грудня) з нульовими продажами."""
    keys = df[["level", "name"]].drop_duplicates()
    full = keys.merge(pd.DataFrame({"date": dates}), how="cross")
    return full.merge(df, on=["level", "name", "date"], how="left").fillna(0)


def main():
    DATA_DIR.mkdir(exist_ok=True)

    train = pd.read_csv(fetch("train.csv"), parse_dates=["date"],
                        usecols=["date", "store_nbr", "family", "sales", "onpromotion"])
    train = train[train["date"] >= START]
    test = pd.read_csv(fetch("test.csv"), parse_dates=["date"],
                       usecols=["date", "store_nbr", "family", "onpromotion"])
    stores = pd.read_csv(fetch("stores.csv"))
    oil = pd.read_csv(fetch("oil.csv"), parse_dates=["date"])
    holidays = pd.read_csv(fetch("holidays_events.csv"), parse_dates=["date"])

    history_dates = pd.date_range(train["date"].min(), train["date"].max())
    future_dates = pd.date_range(test["date"].min(), test["date"].max())

    series = fill_dates(aggregate(train, stores), history_dates)
    future = fill_dates(aggregate(test, stores), future_dates)
    series.to_csv(DATA_DIR / "series.csv", index=False)
    future.to_csv(DATA_DIR / "future.csv", index=False)

    # Календар зовнішніх факторів на історію + горизонт прогнозу
    cal = pd.DataFrame({"date": history_dates.append(future_dates)})
    national = holidays[(holidays["locale"] == "National") & (~holidays["transferred"])
                        & (holidays["type"] != "Work Day")]
    names = national.drop_duplicates("date").set_index("date")["description"]
    cal["holiday"] = cal["date"].isin(national["date"]).astype(int)
    cal["holiday_name"] = cal["date"].map(names).fillna("")
    cal["closed"] = ((cal["date"].dt.month == 1) & (cal["date"].dt.day == 1)
                     | (cal["date"].dt.month == 12) & (cal["date"].dt.day == 25)).astype(int)
    # У державному секторі Еквадору зарплату платять 15-го та в останній день місяця
    cal["payday"] = ((cal["date"].dt.day == 15) | cal["date"].dt.is_month_end).astype(int)
    # Землетрус 16.04.2016 на кілька тижнів змінив структуру попиту
    cal["earthquake"] = cal["date"].between("2016-04-16", "2016-05-15").astype(int)
    oil_daily = oil.set_index("date")["dcoilwtico"].reindex(cal["date"]).ffill().bfill()
    cal["oil"] = oil_daily.to_numpy()
    cal.to_csv(DATA_DIR / "calendar.csv", index=False)

    stores.assign(name="Магазин " + stores["store_nbr"].astype(str)).to_csv(DATA_DIR / "stores.csv", index=False)

    print(f"Рядів: {series[['level', 'name']].drop_duplicates().shape[0]}, "
          f"історія {history_dates[0].date()} – {history_dates[-1].date()}, "
          f"горизонт прогнозу до {future_dates[-1].date()}")


if __name__ == "__main__":
    main()
