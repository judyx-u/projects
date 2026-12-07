"""
Проєкт 1: Прогнозування цін нерухомості.

Пайплайн (Algorithm 1 з програми курсу):
LoadData -> FeatureEngineering -> SplitData -> ScaleFeatures ->
Train (Random Forest, XGBoost, LightGBM, ансамбль XGBoost+LightGBM) ->
EvaluateModel -> збереження моделі та скейлера для API.
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.ensemble import EnsembleRegressor
from src.features import TARGET, engineer_features

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def load_data() -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)
    df = fetch_california_housing(data_home=DATA_DIR, as_frame=True).frame
    # Значення цільової змінної обрізані зверху на 5.0 ($500k) — це не реальні ціни, прибираємо
    return df[df[TARGET] < 5.0].reset_index(drop=True)


def evaluate(name, y_true, y_pred) -> dict:
    ape = np.abs(y_pred - y_true) / y_true
    metrics = {
        "model": name,
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_%": float(ape.mean() * 100),
        "MedianAPE_%": float(np.median(ape) * 100),
        "within_7%_share": float((ape <= 0.07).mean()),
    }
    print(
        f"{name:<22} RMSE={metrics['RMSE']:.4f}  MAE={metrics['MAE']:.4f}  R2={metrics['R2']:.4f}  "
        f"MAPE={metrics['MAPE_%']:.2f}%  MedianAPE={metrics['MedianAPE_%']:.2f}%"
    )
    return metrics


def save_eda(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(df[TARGET], bins=50, ax=axes[0])
    axes[0].set_title("Розподіл цін (x$100k)")
    sc = axes[1].scatter(df["Longitude"], df["Latitude"], c=df[TARGET], s=2, cmap="viridis")
    fig.colorbar(sc, ax=axes[1])
    axes[1].set_title("Ціни на карті")
    sns.heatmap(df.corr(), cmap="coolwarm", center=0, ax=axes[2], annot=True, fmt=".2f", annot_kws={"size": 7})
    axes[2].set_title("Кореляції")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "eda.png", dpi=110)
    plt.close(fig)


def save_feature_importance(model, feature_names):
    imp = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
    imp = imp.sort_values("importance", ascending=False)
    imp.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=imp, x="importance", y="feature", ax=ax)
    ax.set_title("Важливість ознак (Random Forest)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "feature_importance.png", dpi=110)
    plt.close(fig)
    return imp


def save_pred_plot(y_true, y_pred, name):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=3, alpha=0.4)
    lim = [0, max(y_true.max(), y_pred.max())]
    ax.plot(lim, lim, "r--")
    ax.set_xlabel("Фактична ціна")
    ax.set_ylabel("Прогноз")
    ax.set_title(f"Прогноз vs факт — {name}")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "pred_vs_actual.png", dpi=110)
    plt.close(fig)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = load_data()
    print(f"Завантажено {len(df)} записів")
    save_eda(df)

    X = engineer_features(df)
    y = df[TARGET].values
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    test_index = X_test.index
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Random Forest (Лістинг 1)
    rf = RandomForestRegressor(
        n_estimators=100, max_depth=15, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)

    # XGBoost (Лістинг 2)
    xgb_model = xgb.XGBRegressor(
        n_estimators=1000, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42
    )
    xgb_model.fit(X_train, y_train)

    # LightGBM
    lgb_model = lgb.LGBMRegressor(
        n_estimators=1000, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, random_state=42, verbose=-1,
    )
    lgb_model.fit(X_train, y_train)

    ensemble = EnsembleRegressor([xgb_model, lgb_model])

    candidates = {
        "RandomForest": rf,
        "XGBoost": xgb_model,
        "LightGBM": lgb_model,
        "Ensemble(XGB+LGBM)": ensemble,
    }
    print("\nОцінка на тестовій вибірці:")
    results = {name: evaluate(name, y_test, m.predict(X_test)) for name, m in candidates.items()}

    best_name = min(results, key=lambda n: results[n]["RMSE"])
    best_model = candidates[best_name]
    print(f"\nНайкраща модель: {best_name}")

    save_feature_importance(rf, feature_names)
    save_pred_plot(y_test, best_model.predict(X_test), best_name)
    pd.DataFrame(results.values()).to_csv(REPORTS_DIR / "metrics.csv", index=False)

    # Дані для дашборду Streamlit: весь датасет і прогнози на тестовій вибірці
    df.assign(is_test=df.index.isin(test_index)).to_csv(REPORTS_DIR / "housing.csv", index=False)
    test_preds = df.loc[test_index].copy()
    for name, m in candidates.items():
        test_preds[f"pred_{name}"] = m.predict(X_test)
    test_preds.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    joblib.dump(best_model, MODELS_DIR / "house_price_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    with open(MODELS_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump(
            {"best_model": best_name, "feature_names": feature_names, "metrics": results,
             "target_unit": "USD x100000", "train_size": len(X_train), "test_size": len(X_test)},
            f, indent=2, ensure_ascii=False,
        )
    print(f"Модель збережено в {MODELS_DIR}")


if __name__ == "__main__":
    main()
