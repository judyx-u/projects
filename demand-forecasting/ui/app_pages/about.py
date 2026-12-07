import streamlit as st

from common import API_URL

st.title("Про проєкт", icon=":material/info:")
st.markdown(
    "**Проєкт 2 · Прогнозування попиту в рітейлі** — proof-of-concept системи прогнозування продажів "
    "для мережі магазинів. Неточні прогнози коштують рітейлу близько **\\$1.1 трлн** на рік: "
    "надлишкові запаси псуються, а порожні полиці означають втрачені продажі."
)

with st.container(horizontal=True):
    for name, icon in [("Python", "code"), ("pandas", "table_chart"), ("Prophet", "waves"), ("LightGBM", "bolt"),
                       ("Flask", "api"), ("Streamlit", "dashboard"), ("Docker", "deployed_code")]:
        st.badge(name, icon=f":material/{icon}:", color="primary")

c1, c2 = st.columns(2, gap="medium")
with c1, st.container(border=True, height="stretch"):
    st.subheader("Мета", icon=":material/flag:")
    st.markdown(
        "- Прогноз продажів на **16 днів** для мережі, 33 категорій і 54 магазинів\n"
        "- Урахування **сезонності, свят, днів зарплати та промоакцій**\n"
        "- Гібридний підхід із програми: **Prophet + LightGBM** на лагових ознаках\n"
        "- **Сценарії «що, якщо»** для промоакцій і рекомендований рівень запасу\n"
        "- Автоматичне оновлення: API підхоплює нові прогнози після перенавчання"
    )
with c2, st.container(border=True, height="stretch"):
    st.subheader("Дані", icon=":material/database:")
    st.markdown(
        "**Store Sales – Time Series Forecasting** (Kaggle): мережа Corporación Favorita, Еквадор.\n\n"
        "Близько 1.7 млн записів продажів за 2015–2017 роки, агреговані у **88 часових рядів**. "
        "Зовнішні фактори: календар державних свят, ціна нафти (економіка Еквадору залежить від неї; "
        "у програмі на цьому місці погода), дні зарплати, землетрус 2016 року."
    )

with st.container(border=True):
    st.subheader("ML-пайплайн", icon=":material/account_tree:")
    st.mermaid_chart(
        """
        flowchart LR
            A[(Store Sales)] --> B[Агрегація:<br/>мережа / категорії / магазини]
            K[(Свята, нафта,<br/>зарплати)] --> C
            B --> C[Prophet:<br/>тренд + сезонність<br/>+ регресори]
            B --> D[Лагові ознаки<br/>16 / 21 / 28 днів]
            C --> E[LightGBM:<br/>корекція залишків]
            D --> E
            D --> F[LightGBM<br/>окремо]
            C --> G{Ковзна валідація<br/>3 × 16 днів}
            E --> G
            F --> G
            G --> H[(Прогноз<br/>на 16 днів)]
        """,
        alt="Схема пайплайну прогнозування попиту",
    )
    st.caption("Усі лагові ознаки не коротші за горизонт прогнозу (16 днів), тому модель не використовує "
               "даних, яких на момент прогнозу ще не існує.")

with st.container(border=True):
    st.subheader("Архітектура сервісу", icon=":material/hub:")
    st.mermaid_chart(
        """
        flowchart LR
            T[train.py<br/>за розкладом] --> R[(forecasts.csv<br/>model_info.json)]
            R -- автопідхоплення --> A[Flask API<br/>:5001]
            U((Користувач)) --> S[Streamlit UI<br/>:8502]
            S -- REST / JSON --> A
        """,
        alt="Архітектура: навчання оновлює прогнози, API їх віддає, Streamlit показує",
    )

with st.container(border=True):
    st.subheader("REST API", icon=":material/api:")
    st.table(
        {
            "Метод": ["GET", "GET", "GET", "GET"],
            "Шлях": ["/health", "/model/info", "/series", "/forecast"],
            "Опис": ["Статус сервісу", "Модель і метрики валідації", "Перелік доступних рядів",
                     "Прогноз: level, name, horizon, scenario"],
        },
        alt="Перелік ендпоінтів API",
    )
    st.code(f'curl "{API_URL}/forecast?level=family&name=BEVERAGES&horizon=7&scenario=promo_150"', language="bash")

with st.expander("Обмеження та подальший розвиток", icon=":material/lightbulb:"):
    st.markdown(
        "- На цих даних **чистий LightGBM точніший за гібрид**, а Prophet окремо поступається навіть "
        "наївному прогнозу — це чесний результат валідації, а не помилка.\n"
        "- Сценарії промо рахуються через **еластичність із Prophet**, бо дерева не вміють екстраполювати. "
        "Це оцінка зв'язку в даних, а не гарантований ефект.\n"
        "- Прогноз будується для агрегатів; рівень «магазин × категорія» (1 782 ряди) у POC не входить.\n\n"
        "**Далі:** ієрархічне узгодження прогнозів, квантильна регресія для інтервалів, "
        "щоденне перенавчання за розкладом, моніторинг точності на нових даних."
    )
