class EnsembleRegressor:
    """Усереднення прогнозів кількох моделей (TrainEnsemble з Algorithm 1).

    Винесено в окремий модуль, щоб joblib міг завантажити модель у API.
    """

    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights or [1 / len(models)] * len(models)

    def predict(self, X):
        return sum(w * m.predict(X) for m, w in zip(self.models, self.weights))
