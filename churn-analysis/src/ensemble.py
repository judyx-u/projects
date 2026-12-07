import numpy as np
import pandas as pd

from src.features import source_of


class ChurnEnsemble:
    """Зважене усереднення ймовірностей кількох класифікаторів.

    Ваги пропорційні ROC-AUC на крос-валідації (ідея Лістингу 6 програми).
    """

    def __init__(self, models: dict, weights: dict):
        self.models = models
        total = sum(weights.values())
        self.weights = {name: w / total for name, w in weights.items()}

    def predict_proba(self, X):
        p = sum(self.weights[name] * m.predict_proba(X)[:, 1] for name, m in self.models.items())
        return np.column_stack([1 - p, p])


def explain(lgbm_model, X: pd.DataFrame) -> pd.DataFrame:
    """Внески ознак у прогноз (SHAP-значення LightGBM), згруповані за вихідними полями.

    Додатне значення підвищує ризик відтоку, від'ємне — знижує. Одиниці — логарифм шансів.
    """
    contrib = lgbm_model.booster_.predict(X, pred_contrib=True)[:, :-1]
    frame = pd.DataFrame(contrib, columns=X.columns, index=X.index)
    return frame.T.groupby(source_of).sum().T
