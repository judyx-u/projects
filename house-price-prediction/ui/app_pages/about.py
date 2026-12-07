import streamlit as st

from common import API_URL

st.title("Про проєкт", icon=":material/info:")
st.markdown(
    "**Проєкт 1 · Прогнозування цін нерухомості** — proof-of-concept сервісу автоматизованої оцінки житла "
    "з курсу «Наука про дані». Ринок нерухомості перевищує **\\$3.7 трлн**, і швидка, обґрунтована оцінка "
    "вартості потрібна інвесторам, банкам і покупцям."
)

with st.container(horizontal=True):
    for label, icon in [("Python", "code"), ("pandas", "table_chart"), ("scikit-learn", "model_training"),
                        ("XGBoost", "park"), ("LightGBM", "bolt"), ("Flask", "api"),
                        ("Streamlit", "dashboard"), ("Docker", "deployed_code")]:
        st.badge(label, icon=f":material/{icon}:", color="primary")

c1, c2 = st.columns(2, gap="medium")
with c1, st.container(border=True, height="stretch"):
    st.subheader("Мета", icon=":material/flag:")
    st.markdown(
        "- API для **миттєвої оцінки** житла за локаційними, структурними та ринковими ознаками\n"
        "- Порівняння алгоритмів на деревах рішень: **Random Forest, XGBoost, LightGBM**\n"
        "- Цільова точність — **5–7%** від ринкової вартості\n"
        "- Контейнеризований деплой: Flask API + Streamlit UI у Docker Compose"
    )
with c2, st.container(border=True, height="stretch"):
    st.subheader("Дані", icon=":material/database:")
    st.markdown(
        "**California Housing** (перепис США 1990 р.) — 20 640 кварталів, після очищення 19 648.\n\n"
        "Записи з ціною, обрізаною на \\$500k, прибрано. До 8 вихідних ознак додано 11 нових: "
        "кімнат на людину, частку спалень, дохід на кімнату, відстані до Лос-Анджелеса, "
        "Сан-Франциско, Сан-Дієго й Сан-Хосе та повернуті координати."
    )

with st.container(border=True):
    st.subheader("ML-пайплайн", icon=":material/account_tree:")
    st.mermaid_chart(
        """
        flowchart LR
            A[(California<br/>Housing)] --> B[Очищення]
            B --> C[Інженерія<br/>ознак]
            C --> D[Train / Test<br/>80 / 20]
            D --> E[StandardScaler]
            E --> F1[Random Forest]
            E --> F2[XGBoost]
            E --> F3[LightGBM]
            F2 --> G[Ансамбль<br/>XGB + LGBM]
            F3 --> G
            F1 --> H{Вибір за RMSE}
            G --> H
            H --> I[(model.pkl<br/>scaler.pkl)]
        """,
        alt="Схема ML-пайплайну від даних до збереженої моделі",
    )

with st.container(border=True):
    st.subheader("Архітектура сервісу", icon=":material/hub:")
    st.mermaid_chart(
        """
        flowchart LR
            U((Користувач)) --> S[Streamlit UI<br/>:8501]
            S -- REST / JSON --> A[Flask API<br/>gunicorn :5000]
            A --> M[(Модель +<br/>скейлер)]
            subgraph Docker Compose
                S
                A
                M
            end
        """,
        alt="Архітектура: Streamlit звертається до Flask API, який використовує модель",
    )

with st.container(border=True):
    st.subheader("REST API", icon=":material/api:")
    st.table(
        {
            "Метод": ["GET", "GET", "POST", "POST"],
            "Шлях": ["/health", "/model/info", "/predict/price", "/predict/batch"],
            "Опис": ["Статус сервісу", "Модель, ознаки, метрики", "Прогноз для одного об'єкта", "Прогноз для масиву об'єктів"],
        },
        alt="Перелік ендпоінтів API",
    )
    st.code(
        f"""curl -X POST {API_URL}/predict/price \\
  -H "Content-Type: application/json" \\
  -d '{{"MedInc": 8.33, "HouseAge": 41, "AveRooms": 6.98, "AveBedrms": 1.02,
       "Population": 322, "AveOccup": 2.56, "Latitude": 37.88, "Longitude": -122.23}}'""",
        language="bash",
    )

with st.expander("Обмеження та подальший розвиток", icon=":material/lightbulb:"):
    st.markdown(
        "Медіанна похибка ≈ **10%**, тож ціль 5–7% поки не досягнута. Причина — дані: кожен запис "
        "описує квартал загалом, без площі, стану чи типу будинку.\n\n"
        "**Що покращить точність:**\n"
        "1. Дані на рівні окремого об'єкта (Kaggle *House Prices – Advanced Regression*, 79 ознак)\n"
        "2. Підбір гіперпараметрів (Optuna, GridSearchCV) і крос-валідація\n"
        "3. Логарифмування цільової змінної, стекінг моделей\n"
        "4. MLOps: трекінг експериментів у MLflow, моніторинг дрейфу даних"
    )
