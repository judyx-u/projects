# Проєкт з розробки системи аналізу даних

Зімірська Юліана, група ФеІ-42, ЛНУ ім. Івана Франка, 2026.

| Папка | Проєкт | Задача | Найкращий результат |
|---|---|---|---|
| [house-price-prediction](house-price-prediction) | №1 Прогнозування цін нерухомості | регресія | Ансамбль XGBoost + LightGBM, R² = 0,842 |
| [demand-forecasting](demand-forecasting) | №2 Прогнозування попиту в рітейлі | часові ряди | LightGBM, WAPE = 7,1% |
| [churn-analysis](churn-analysis) | №4 Аналіз відтоку клієнтів | класифікація | Зважений ансамбль, ROC-AUC = 0,846 |
| [fake-news-detection](fake-news-detection) | Fake news detection (Tool Battle) | класифікація тексту | TF-IDF + LR / boosting, rank blend |

Кожен проєкт (1, 2, 4): `train.py` → Flask REST API (`app.py`) → Streamlit UI (`ui/`) → Docker Compose, тести pytest.
Інструкції запуску — у README кожної папки.

- [Звіти](Звіти) — звіти до проєктів (docx, pdf)
- [Відповіді на контрольні питання](Відповіді_на_контрольні_питання_Зімірська_ФеІ-42.txt)
