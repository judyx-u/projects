# Проєкт 1: Прогнозування цін нерухомості

POC-сервіс миттєвої оцінки вартості житлової нерухомості на основі локаційних, структурних
та ринкових характеристик. Цільова точність з програми курсу — 5–7% від ринкової вартості.

## Дані

**California Housing** (scikit-learn, рекомендований датасет для Проєкту 1, розд. 18.5.2) —
20 640 кварталів Каліфорнії, перепис 1990 р. Завантажується автоматично в `data/`.
Записи з обрізаною ціною (≥ $500k) прибрано, бо це не реальні значення.

| Ознака | Опис |
|---|---|
| MedInc | медіанний дохід, x$10 000 |
| HouseAge | медіанний вік будинків |
| AveRooms / AveBedrms | сер. кількість кімнат / спалень |
| Population / AveOccup | населення / сер. мешканців на домогосподарство |
| Latitude / Longitude | координати |

**Інженерія ознак** ([src/features.py](src/features.py)): кімнати на людину, частка спалень,
дохід на кімнату, відстані до Лос-Анджелеса, Сан-Франциско, Сан-Дієго, Сан-Хосе, повернуті координати.

## Пайплайн (Algorithm 1)

`LoadData → FeatureEngineering → SplitData (80/20) → StandardScaler →
RandomForest / XGBoost / LightGBM / Ensemble(XGB+LGBM) → Evaluate → збереження найкращої моделі`

## Результати

Тестова вибірка — 3 930 записів (ціни в x$100k):

| Модель | RMSE | MAE | R² | MAPE | Медіанна похибка |
|---|---|---|---|---|---|
| Random Forest | 0.433 | 0.283 | 0.804 | 17.2% | 10.7% |
| XGBoost | 0.393 | 0.256 | 0.839 | 15.5% | 9.9% |
| LightGBM | 0.393 | 0.255 | 0.839 | 15.3% | 10.0% |
| **Ensemble (XGB+LGBM)** | **0.389** | **0.252** | **0.842** | **15.2%** | **9.8%** |

Найкраща модель — ансамбль XGBoost + LightGBM, саме вона працює в API.

**Висновок щодо цілі 5–7%.** Медіанна похибка ≈ 10%, тобто ціль POC поки не досягнута.
Причина — датасет: кожен запис це медіана по кварталу 1990 р., без площі, стану чи типу
будинку. Для наближення до 5–7% потрібні дані на рівні окремого об'єкта
(напр. *House Prices – Advanced Regression* з Kaggle, 79 ознак), підбір гіперпараметрів
(Optuna / GridSearchCV) та логарифмування цільової змінної.

Графіки в `reports/`: `eda.png`, `feature_importance.png`, `pred_vs_actual.png`.
`train.py` також зберігає `housing.csv` і `test_predictions.csv` — їх використовує дашборд.

## Інтерфейс (Streamlit)

Багатосторінковий застосунок з власною темою (світла й темна):

- **Оцінка вартості** — форма з готовими районами (Сан-Франциско, Пало-Альто, …), прогноз,
  ціновий сегмент, порівняння з ринком і сусідами, карта з 10 найближчими кварталами,
  графік «що впливає на ціну», історія оцінок з експортом у CSV.
- **Огляд ринку** — фільтри, KPI, 3D-карта цін, розподіли, залежності ціни від доходу,
  віку будинків і відстані до мегаполіса, порівняння регіонів.
- **Якість моделі** — метрики, порівняння алгоритмів, прогноз vs факт, розподіл похибок,
  важливість ознак, точність за ціновими сегментами.
- **Про проєкт** — мета, дані, схеми пайплайну й архітектури, опис API.

## Запуск локально

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py                         # навчання, збереження в models/
python app.py                           # API на http://localhost:5000
streamlit run ui/streamlit_app.py       # UI на http://localhost:8501
pytest -q                               # тести API
```

## Запуск у Docker

Спочатку `python train.py` (образ API копіює готові `models/`), потім:

```bash
docker compose up --build
```

API — http://localhost:5000, UI — http://localhost:8501.

## API

| Метод | Шлях | Опис |
|---|---|---|
| GET | `/health` | статус сервісу |
| GET | `/model/info` | модель, ознаки, метрики |
| POST | `/predict/price` | прогноз для одного об'єкта |
| POST | `/predict/batch` | прогноз для масиву об'єктів |

Приклад:

```bash
curl -X POST http://localhost:5000/predict/price -H "Content-Type: application/json" -d "{\"MedInc\":8.3252,\"HouseAge\":41,\"AveRooms\":6.98,\"AveBedrms\":1.02,\"Population\":322,\"AveOccup\":2.56,\"Latitude\":37.88,\"Longitude\":-122.23}"
```

Відповідь:

```json
{"predicted_price": 374736.5, "price_range": {"min": 355999.67, "max": 393473.32}, "currency": "USD"}
```

## Структура

```
app.py                 Flask API
train.py               навчання та оцінка моделей
src/features.py        інженерія ознак (спільна для train і API)
src/ensemble.py        ансамбль XGBoost + LightGBM
ui/streamlit_app.py    інтерфейс Streamlit
tests/test_api.py      тести API
models/                збережені модель, скейлер, model_info.json
reports/               метрики та графіки
Dockerfile, ui/Dockerfile, docker-compose.yml
```
