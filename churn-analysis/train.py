"""
Проєкт 4: Аналіз відтоку клієнтів (Telco Customer Churn).

Пайплайн: очищення -> інженерія ознак -> стратифікований поділ 80/20 ->
Logistic Regression (базова лінія), Random Forest, XGBoost, LightGBM, зважений ансамбль ->
оцінка (ROC-AUC, PR-AUC, F1, recall) -> збереження найкращої моделі для API.
"""
import json
import urllib.request
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.ensemble import ChurnEnsemble, explain
from src.features import ID_COL, TARGET, clean, engineer_features
from src.recommend import HIGH_RISK, recommend, risk_level

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"
DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

warnings.filterwarnings("ignore")


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return clean(pd.read_csv(DATA_PATH))


def make_models() -> dict:
    return {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
        "RandomForest": RandomForestClassifier(n_estimators=400, min_samples_leaf=5, random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=3, random_state=42, eval_metric="logloss",
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1,
        ),
    }


def evaluate(name, y_true, proba) -> dict:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    best_thr = float(thresholds[np.argmax(f1[:-1])])
    pred = proba >= 0.5
    metrics = {
        "model": name,
        "ROC_AUC": float(roc_auc_score(y_true, proba)),
        "PR_AUC": float(average_precision_score(y_true, proba)),
        "Precision": float(precision_score(y_true, pred)),
        "Recall": float(recall_score(y_true, pred)),
        "F1": float(f1_score(y_true, pred)),
        "Brier": float(brier_score_loss(y_true, proba)),
        "best_threshold": best_thr,
        "F1_best": float(f1_score(y_true, proba >= best_thr)),
        "Recall_best": float(recall_score(y_true, proba >= best_thr)),
    }
    print(f"{name:<20} ROC-AUC={metrics['ROC_AUC']:.4f}  PR-AUC={metrics['PR_AUC']:.4f}  "
          f"F1={metrics['F1']:.3f}  Recall={metrics['Recall']:.3f}  "
          f"(поріг {best_thr:.2f}: F1={metrics['F1_best']:.3f}, Recall={metrics['Recall_best']:.3f})")
    return metrics


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = load_data()
    X, y = engineer_features(df), df[TARGET]
    print(f"Клієнтів: {len(df)}, відтік: {y.mean():.1%}, ознак: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Ваги ансамблю — за ROC-AUC на крос-валідації (лише навчальна вибірка)
    models, cv_auc = make_models(), {}
    for name, model in models.items():
        oof = cross_val_predict(clone(model), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        cv_auc[name] = float(roc_auc_score(y_train, oof))
        model.fit(X_train, y_train)
    ensemble = ChurnEnsemble(models, cv_auc)
    candidates = {**models, "Ensemble": ensemble}

    print("\nОцінка на тестовій вибірці:")
    test_proba = {name: m.predict_proba(X_test)[:, 1] for name, m in candidates.items()}
    results = {name: evaluate(name, y_test, p) for name, p in test_proba.items()}
    best_name = max(results, key=lambda n: results[n]["ROC_AUC"])
    best_model = candidates[best_name]
    threshold = results[best_name]["best_threshold"]
    print(f"\nНайкраща модель: {best_name} (поріг класифікації {threshold:.2f})")

    # --- Звіти для дашборду --------------------------------------------------
    pd.DataFrame(results.values()).assign(cv_ROC_AUC=lambda d: d["model"].map(cv_auc)) \
        .to_csv(REPORTS_DIR / "metrics.csv", index=False)
    pd.DataFrame({"actual": y_test.to_numpy(), **test_proba}).to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    roc_rows, pr_rows = [], []
    for name, proba in test_proba.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        idx = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
        roc_rows.append(pd.DataFrame({"model": name, "fpr": fpr[idx], "tpr": tpr[idx]}))
        prec, rec, _ = precision_recall_curve(y_test, proba)
        idx = np.unique(np.linspace(0, len(prec) - 1, 200).astype(int))
        pr_rows.append(pd.DataFrame({"model": name, "recall": rec[idx], "precision": prec[idx]}))
    pd.concat(roc_rows).to_csv(REPORTS_DIR / "roc_curve.csv", index=False)
    pd.concat(pr_rows).to_csv(REPORTS_DIR / "pr_curve.csv", index=False)

    frac_pos, mean_pred = calibration_curve(y_test, test_proba[best_name], n_bins=10, strategy="quantile")
    pd.DataFrame({"predicted": mean_pred, "actual": frac_pos}).to_csv(REPORTS_DIR / "calibration.csv", index=False)

    lgbm = models["LightGBM"]
    contrib = explain(lgbm, X_test)
    pd.DataFrame({"feature": contrib.columns, "importance": contrib.abs().mean().to_numpy()}) \
        .sort_values("importance", ascending=False).to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    # Чесні оцінки для всієї бази: кожен клієнт оцінений моделлю, яка його не бачила (out-of-fold)
    print("Оцінюю всю клієнтську базу (out-of-fold)…")
    oof = np.zeros(len(df))
    oof_contrib = pd.DataFrame(0.0, index=X.index, columns=contrib.columns)
    for train_idx, test_idx in cv.split(X, y):
        fold_models = {n: clone(m).fit(X.iloc[train_idx], y.iloc[train_idx]) for n, m in make_models().items()}
        scorer = ChurnEnsemble(fold_models, cv_auc) if best_name == "Ensemble" else fold_models[best_name]
        oof[test_idx] = scorer.predict_proba(X.iloc[test_idx])[:, 1]
        oof_contrib.iloc[test_idx] = explain(fold_models["LightGBM"], X.iloc[test_idx]).to_numpy()

    price_q75 = float(df["MonthlyCharges"].quantile(0.75))
    scored = df.copy()
    scored["churn_proba"] = oof
    scored["risk"] = [risk_level(p) for p in oof]
    records = df.to_dict(orient="records")
    recs = [recommend(c, oof_contrib.iloc[i].to_dict(), price_q75) for i, c in enumerate(records)]
    scored["recommendations"] = [" | ".join(r["text"] for r in rs) for rs in recs]
    scored["top_factor"] = oof_contrib.idxmax(axis=1).to_numpy()
    scored.to_csv(REPORTS_DIR / "scored_customers.csv", index=False)
    print(f"Високий ризик (> {HIGH_RISK:.0%}): {(oof > HIGH_RISK).sum()} клієнтів, "
          f"з них реально пішли {y[oof > HIGH_RISK].mean():.0%}")

    # --- Модель для API: перенавчання на всіх даних -----------------------------
    final_models = {n: m.fit(X, y) for n, m in make_models().items()}
    final = ChurnEnsemble(final_models, cv_auc) if best_name == "Ensemble" else final_models[best_name]
    joblib.dump({"model": final, "explainer": final_models["LightGBM"], "feature_names": list(X.columns)},
                MODELS_DIR / "churn_model.pkl")
    with open(MODELS_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_model": best_name, "threshold": threshold, "high_risk_threshold": HIGH_RISK,
            "price_q75": price_q75, "churn_rate": float(y.mean()), "n_customers": int(len(df)),
            "feature_names": list(X.columns), "ensemble_weights": ensemble.weights, "metrics": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"Модель збережено в {MODELS_DIR}")


if __name__ == "__main__":
    main()
