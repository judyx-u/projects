import streamlit as st

from common import API_URL

st.title("Про проєкт", icon=":material/info:")
st.markdown(
    "**Проєкт 4 · Аналіз відтоку клієнтів** — proof-of-concept системи, яка знаходить клієнтів із високим "
    "ризиком відтоку й автоматично пропонує заходи утримання. Втратити клієнта у **5–10 разів дорожче**, "
    "ніж утримати, тому важливо діяти до того, як він піде."
)

with st.container(horizontal=True):
    for label, icon in [("Python", "code"), ("pandas", "table_chart"), ("scikit-learn", "model_training"),
                        ("XGBoost", "park"), ("LightGBM", "bolt"), ("SHAP-внески", "psychology"),
                        ("Flask", "api"), ("Streamlit", "dashboard"), ("Docker", "deployed_code")]:
        st.badge(label, icon=f":material/{icon}:", color="primary")

c1, c2 = st.columns(2, gap="medium")
with c1, st.container(border=True, height="stretch"):
    st.subheader("Мета", icon=":material/flag:")
    st.markdown(
        "- Оцінити **ймовірність відтоку** кожного клієнта\n"
        "- **Пояснити** оцінку: які фактори підвищують ризик саме цього клієнта\n"
        "- Автоматично підібрати **заходи утримання** й оцінити їхній ефект\n"
        "- Порахувати **гроші**: виручку під ризиком і окупність кампанії утримання"
    )
with c2, st.container(border=True, height="stretch"):
    st.subheader("Дані", icon=":material/database:")
    st.markdown(
        "**Telco Customer Churn** (IBM) — 7 043 клієнти телеком-оператора, 26.5% з них пішли.\n\n"
        "19 вихідних ознак: демографія, підключені послуги, тип контракту, спосіб оплати, платежі. "
        "Додано 6 нових: середній платіж за весь час, зміна тарифу, кількість послуг і захисних "
        "послуг, ознака нового клієнта та автоплатежу."
    )

with st.container(border=True):
    st.subheader("ML-пайплайн", icon=":material/account_tree:")
    st.mermaid_chart(
        """
        flowchart LR
            A[(Telco<br/>Churn)] --> B[Очищення]
            B --> C[Інженерія<br/>ознак]
            C --> D[Train / Test<br/>80 / 20]
            D --> E1[Логістична<br/>регресія]
            D --> E2[Random Forest]
            D --> E3[XGBoost]
            D --> E4[LightGBM]
            E1 --> F[Зважений<br/>ансамбль]
            E2 --> F
            E3 --> F
            E4 --> F
            F --> G{Вибір за<br/>ROC-AUC}
            G --> H[(churn_model.pkl)]
            E4 -.-> I[SHAP-внески<br/>факторів]
        """,
        alt="Схема ML-пайплайну від даних до збереженої моделі",
    )

with st.container(border=True):
    st.subheader("Як народжується рекомендація", icon=":material/tips_and_updates:")
    st.mermaid_chart(
        """
        flowchart LR
            C((Клієнт)) --> P[Імовірність<br/>відтоку]
            C --> S[Внески факторів]
            P --> R{Рівень ризику}
            S --> Q[Правила утримання,<br/>впорядковані за внеском]
            R --> O[Персональні<br/>рекомендації]
            Q --> O
            O --> W[Оцінка ефекту<br/>«що, якщо»]
        """,
        alt="Схема: від профілю клієнта до персональних рекомендацій",
    )
    st.caption("Правило спрацьовує, якщо клієнт має відповідну ознаку (наприклад, помісячний контракт). "
               "Порядок рекомендацій визначає те, наскільки ця ознака підвищує ризик саме цього клієнта.")

with st.container(border=True):
    st.subheader("REST API", icon=":material/api:")
    st.table(
        {
            "Метод": ["GET", "GET", "POST", "POST"],
            "Шлях": ["/health", "/model/info", "/predict", "/predict/batch"],
            "Опис": ["Статус сервісу", "Модель, поріг, метрики",
                     "Ризик, фактори й рекомендації для одного клієнта", "Оцінка масиву клієнтів"],
        },
        alt="Перелік ендпоінтів API",
    )
    st.code(
        f"""curl -X POST {API_URL}/predict -H "Content-Type: application/json" -d '{{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 3,
  "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
  "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
  "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
  "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 94.0, "TotalCharges": 282.0}}'""",
        language="bash",
    )

with st.expander("Обмеження та подальший розвиток", icon=":material/lightbulb:"):
    st.markdown(
        "- Дані — **зріз на один момент**: немає історії звернень, скарг, динаміки використання послуг.\n"
        "- Оцінка ефекту заходів показує **зв'язок у даних, а не причинний ефект**. Справжній ефект "
        "дає лише A/B-тест кампанії.\n"
        "- Успішність і вартість утримання в симуляторі — **припущення**, їх треба брати з реальних кампаній.\n\n"
        "**Далі:** uplift-моделювання (кого пропозиція справді переконає), аналіз виживання "
        "(коли клієнт піде), моніторинг дрейфу даних і регулярне перенавчання."
    )
