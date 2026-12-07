"""
Проєкт 2: Прогнозування попиту в рітейлі.

Гібридний підхід із програми курсу (Лістинг 5):
  1. Prophet — базовий прогноз: тренд, тижнева й річна сезонність, зовнішні регресори
     (промоакції, свята, ціна нафти замість погоди — Еквадор залежить від нафти).
  2. LightGBM — корекція залишків Prophet за лаговими ознаками.

Оцінка: ковзна валідація на останніх 3 вікнах по 16 днів (горизонт змагання Kaggle).
Порівнюються: сезонний наївний прогноз, Prophet, LightGBM, гібрид Prophet + LightGBM.
Після цього моделі перенавчаються на всіх даних і будують прогноз на наступні 16 днів.
"""
import json
import logging
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from prophet import Prophet

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

HORIZON = 16
N_FOLDS = 3
# У програмі 0.05; на цих даних тренд ламається частіше, 0.2 дає вдвічі меншу похибку
CHANGEPOINT_PRIOR_SCALE = 0.2
REGRESSORS = ["promo_dev", "holiday", "closed", "payday", "earthquake", "oil"]
# Сценарії "що, якщо": множник кількості товарів на промо в горизонті прогнозу
SCENARIOS = {"promo_50": 0.5, "promo_75": 0.75, "base": 1.0, "promo_125": 1.25, "promo_150": 1.5, "promo_200": 2.0}
LGB_FEATURES = [
    "series_code", "level_code", "dow", "dom", "month", "promo", "promo_dev", "holiday", "closed",
    "payday", "oil", "lag_16", "lag_21", "lag_28", "roll_mean_7", "roll_mean_28", "roll_std_28",
]
HYBRID_FEATURES = LGB_FEATURES + ["prophet", "resid_mean_7", "resid_mean_28"]

warnings.filterwarnings("ignore")


def load_frame() -> pd.DataFrame:
    """Історія + майбутні дні в одному довгому фреймі; y = log1p(продажі), NaN у майбутньому."""
    series = pd.read_csv(DATA_DIR / "series.csv", parse_dates=["date"])
    future = pd.read_csv(DATA_DIR / "future.csv", parse_dates=["date"]).assign(sales=np.nan)
    cal = pd.read_csv(DATA_DIR / "calendar.csv", parse_dates=["date"]).drop(columns="holiday_name")
    df = pd.concat([series, future], ignore_index=True).merge(cal, on="date")
    df = df.sort_values(["level", "name", "date"]).reset_index(drop=True)
    df["y"] = np.log1p(df["sales"])
    df["promo"] = np.log1p(df["onpromotion"])
    df["series"] = df["level"] + ":" + df["name"]
    # Кількість акцій з роками зростає, тому в моделі — відхилення від власного 28-денного рівня,
    # інакше Prophet плутає промо з трендом
    df["promo_dev"] = df["promo"] - df.groupby("series")["promo"].transform(lambda s: s.rolling(28, min_periods=1).mean())
    return df


def fit_prophet(sdf: pd.DataFrame, cutoff: pd.Timestamp, end: pd.Timestamp, components=False) -> pd.DataFrame:
    """Навчає Prophet на даних до cutoff і повертає прогноз на всі дати до end."""
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    logging.getLogger("prophet").setLevel(logging.ERROR)
    data = sdf.rename(columns={"date": "ds"})
    model = Prophet(
        yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
        changepoint_prior_scale=CHANGEPOINT_PRIOR_SCALE, uncertainty_samples=200,
    )
    for reg in REGRESSORS:
        model.add_regressor(reg)
    model.fit(data.loc[data["ds"] <= cutoff, ["ds", "y"] + REGRESSORS])
    pred = model.predict(data.loc[data["ds"] <= end, ["ds"] + REGRESSORS])
    out = pd.DataFrame({
        "series": sdf["series"].iloc[0], "date": pred["ds"], "prophet": pred["yhat"],
        "band_lo": pred["yhat"] - pred["yhat_lower"], "band_hi": pred["yhat_upper"] - pred["yhat"],
    })
    if components:
        out["trend"], out["weekly"], out["yearly"] = pred["trend"], pred["weekly"], pred["yearly"]
        for reg in REGRESSORS:
            out[f"effect_{reg}"] = pred[reg]
    return out


def prophet_all(df: pd.DataFrame, cutoff, end, components=False) -> pd.DataFrame:
    groups = [g for _, g in df.groupby("series", sort=False)]
    parts = Parallel(n_jobs=-1)(delayed(fit_prophet)(g, cutoff, end, components) for g in groups)
    return pd.concat(parts, ignore_index=True)


def add_features(df: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Лагові ознаки. Усі лаги ≥ горизонту, тож прогноз на 16 днів не заглядає в майбутнє."""
    df = df.copy()
    df["dow"], df["dom"], df["month"] = df["date"].dt.dayofweek, df["date"].dt.day, df["date"].dt.month
    df["series_code"] = df["series"].astype("category").cat.codes
    df["level_code"] = df["level"].astype("category").cat.codes
    known = df["y"].where(df["date"] <= cutoff)
    resid = (df["y"] - df["prophet"]).where(df["date"] <= cutoff)
    g = df["series"]
    for lag in (16, 21, 28):
        df[f"lag_{lag}"] = known.groupby(g).shift(lag)
    base = known.groupby(g).shift(HORIZON)
    df["roll_mean_7"] = base.groupby(g).transform(lambda s: s.rolling(7, min_periods=3).mean())
    df["roll_mean_28"] = base.groupby(g).transform(lambda s: s.rolling(28, min_periods=7).mean())
    df["roll_std_28"] = base.groupby(g).transform(lambda s: s.rolling(28, min_periods=7).std())
    rbase = resid.groupby(g).shift(HORIZON)
    df["resid_mean_7"] = rbase.groupby(g).transform(lambda s: s.rolling(7, min_periods=3).mean())
    df["resid_mean_28"] = rbase.groupby(g).transform(lambda s: s.rolling(28, min_periods=7).mean())
    return df


def make_lgb() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=1000, learning_rate=0.05, num_leaves=31, feature_fraction=0.8,
        bagging_fraction=0.8, bagging_freq=5, random_state=42, verbose=-1,
    )


def fit_predict_trees(feat: pd.DataFrame, cutoff, end):
    """Навчає LightGBM (окремо та як коректор залишків Prophet) і прогнозує горизонт."""
    train = feat[(feat["date"] <= cutoff) & feat["lag_28"].notna() & (feat["closed"] == 0)]
    target = feat[(feat["date"] > cutoff) & (feat["date"] <= end)].copy()

    solo = make_lgb().fit(train[LGB_FEATURES], train["y"], categorical_feature=["series_code", "level_code"])
    corrector = make_lgb().fit(train[HYBRID_FEATURES], train["y"] - train["prophet"],
                               categorical_feature=["series_code", "level_code"])
    target["lgbm"] = solo.predict(target[LGB_FEATURES])
    target["hybrid"] = target["prophet"] + corrector.predict(target[HYBRID_FEATURES])
    return target, solo, corrector


def metrics_table(val: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in ("naive", "prophet", "lgbm", "hybrid"):
        for level, part in [("all", val)] + list(val.groupby("level")):
            actual, pred = part["actual"], part[model].clip(lower=0)
            rows.append({
                "model": model, "level": level,
                "RMSLE": float(np.sqrt(np.mean((np.log1p(pred) - np.log1p(actual)) ** 2))),
                "MAE": float(np.abs(pred - actual).mean()),
                "WAPE_%": float(np.abs(pred - actual).sum() / actual.sum() * 100),
            })
    return pd.DataFrame(rows)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = load_frame()
    last_actual = df.loc[df["y"].notna(), "date"].max()
    n_series = df["series"].nunique()
    print(f"Рядів: {n_series}, історія до {last_actual.date()}")

    # --- Ковзна валідація -----------------------------------------------------
    folds = []
    for fold in range(N_FOLDS, 0, -1):
        cutoff = last_actual - pd.Timedelta(days=HORIZON * fold)
        end = cutoff + pd.Timedelta(days=HORIZON)
        print(f"Фолд {N_FOLDS - fold + 1}/{N_FOLDS}: навчання до {cutoff.date()}, тест до {end.date()}")
        feat = add_features(df.merge(prophet_all(df, cutoff, end), on=["series", "date"], how="left"), cutoff)
        target, _, _ = fit_predict_trees(feat, cutoff, end)
        # Сезонний наївний прогноз: те саме значення, що 7/14/21 днів тому (останнє відоме)
        steps = np.ceil((target["date"] - cutoff).dt.days / 7).astype(int) * 7
        known = df.set_index(["series", "date"])["y"]
        target["naive"] = [known.get((s, d - pd.Timedelta(days=int(k))), np.nan)
                           for s, d, k in zip(target["series"], target["date"], steps)]
        out = target[["level", "name", "date"]].copy()
        out["fold"] = N_FOLDS - fold + 1
        out["actual"] = target["sales"]
        for m in ("naive", "prophet", "lgbm", "hybrid"):
            out[m] = np.expm1(target[m]).clip(lower=0)
        folds.append(out)

    val = pd.concat(folds, ignore_index=True)
    metrics = metrics_table(val)
    overall = metrics[metrics["level"] == "all"].set_index("model")
    print("\nВалідація (усі ряди):")
    print(overall[["RMSLE", "MAE", "WAPE_%"]].round(4).to_string())
    best = overall.drop(index="naive")["RMSLE"].idxmin()
    print(f"\nНайкраща модель: {best}")

    # --- Фінальне навчання та прогноз на майбутнє ----------------------------
    horizon_end = df["date"].max()
    print(f"\nФінальне навчання на всіх даних, прогноз до {horizon_end.date()}")
    prophet_final = prophet_all(df, last_actual, horizon_end, components=True)
    feat = add_features(df.merge(prophet_final[["series", "date", "prophet", "band_lo", "band_hi"]],
                                 on=["series", "date"], how="left"), last_actual)
    _, solo, corrector = fit_predict_trees(feat, last_actual, horizon_end)

    # Чутливість до промо за Prophet: ефект лінійний відносно log1p(кількість товарів на акції)
    eff = prophet_final[prophet_final["date"] <= last_actual].merge(df[["series", "date", "promo_dev"]], on=["series", "date"])
    beta = eff.groupby("series").apply(lambda g: np.polyfit(g["promo_dev"], g["effect_promo_dev"], 1)[0] if g["promo_dev"].std() > 0 else 0.0)

    # Дерева не вміють екстраполювати, тому сценарії будуються еластичністю, а не моделлю;
    # від'ємну (шумову) еластичність обнуляємо: більше акцій не має зменшувати попит
    beta = beta.clip(lower=0)

    sc = feat[feat["date"] > last_actual].copy()
    base = {"prophet": sc["prophet"].to_numpy(), "lgbm": solo.predict(sc[LGB_FEATURES]),
            "hybrid": sc["prophet"].to_numpy() + corrector.predict(sc[HYBRID_FEATURES])}[best]

    # Інтервал 80% — з фактичних помилок найкращої моделі на валідації (окремо для кожного ряду)
    log_err = np.log1p(val["actual"]) - np.log1p(val[best])
    err = val.assign(series=val["level"] + ":" + val["name"], err=log_err).groupby("series")["err"]
    band_lo = -sc["series"].map(err.quantile(0.10)).to_numpy()
    band_hi = sc["series"].map(err.quantile(0.90)).to_numpy()

    forecasts = []
    for scenario, mult in SCENARIOS.items():
        delta = np.log1p(sc["onpromotion"] * mult) - sc["promo"]
        pred = base + sc["series"].map(beta).to_numpy() * delta.to_numpy()
        forecasts.append(pd.DataFrame({
            "level": sc["level"], "name": sc["name"], "date": sc["date"], "scenario": scenario,
            "onpromotion": (sc["onpromotion"] * mult).round(),
            "forecast": np.clip(np.expm1(pred), 0, None),
            "lower": np.clip(np.expm1(pred - np.clip(band_lo, 0, None)), 0, None),
            "upper": np.clip(np.expm1(pred + np.clip(band_hi, 0, None)), 0, None),
        }))
    forecasts = pd.concat(forecasts, ignore_index=True)
    # У дні, коли магазини зачинені, продажів немає
    closed_days = df.loc[df["closed"] == 1, "date"].unique()
    forecasts.loc[forecasts["date"].isin(closed_days), ["forecast", "lower", "upper"]] = 0

    # --- Збереження ---------------------------------------------------------------
    val.to_csv(REPORTS_DIR / "validation.csv", index=False)
    metrics.to_csv(REPORTS_DIR / "metrics.csv", index=False)
    forecasts.to_csv(REPORTS_DIR / "forecasts.csv", index=False)

    comp = prophet_final.merge(df[["series", "level", "name", "date"]], on=["series", "date"])
    comp = comp.loc[comp["date"] <= last_actual, ["level", "name", "date", "trend", "weekly", "yearly"]]
    comp.to_csv(REPORTS_DIR / "components.csv", index=False, float_format="%.4f")
    beta.rename("promo_elasticity").rename_axis("series").reset_index() \
        .to_csv(REPORTS_DIR / "promo_elasticity.csv", index=False, float_format="%.4f")

    shown, shown_features = (corrector, HYBRID_FEATURES) if best == "hybrid" else (solo, LGB_FEATURES)
    pd.DataFrame({"feature": shown_features, "importance": shown.feature_importances_ / shown.feature_importances_.sum()}) \
        .sort_values("importance", ascending=False).to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    joblib.dump({"corrector": corrector, "solo": solo, "features": HYBRID_FEATURES}, MODELS_DIR / "lgbm_models.pkl")
    with open(MODELS_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_model": best, "horizon_days": HORIZON, "n_series": int(n_series), "n_folds": N_FOLDS,
            "history_start": str(df["date"].min().date()), "history_end": str(last_actual.date()),
            "forecast_end": str(horizon_end.date()), "scenarios": SCENARIOS,
            "metrics": overall[["RMSLE", "MAE", "WAPE_%"]].to_dict(orient="index"),
        }, f, indent=2, ensure_ascii=False)
    print(f"Збережено: {REPORTS_DIR}, {MODELS_DIR}")


if __name__ == "__main__":
    main()
