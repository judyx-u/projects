"""Дашборд аналізу відтоку клієнтів (розвиток Лістингу 7 програми курсу)."""
import requests
import streamlit as st

from common import API_URL, api_health, customers, is_custom, score_uploaded

st.set_page_config(page_title="Відтік клієнтів", page_icon=":material/group_remove:", layout="wide")

page = st.navigation(
    [
        st.Page("app_pages/dashboard.py", title="Дашборд", icon=":material/dashboard:", default=True),
        st.Page("app_pages/customers.py", title="Група ризику", icon=":material/warning:"),
        st.Page("app_pages/check.py", title="Перевірка клієнта", icon=":material/person_search:"),
        st.Page("app_pages/model.py", title="Якість моделі", icon=":material/insights:"),
        st.Page("app_pages/about.py", title="Про проєкт", icon=":material/info:"),
    ],
    position="top",
)

with st.sidebar:
    st.header("Retention AI", icon=":material/group_remove:")
    st.caption("Аналіз відтоку клієнтів · Проєкт 4")
    health = api_health()
    if health:
        st.badge("API онлайн", icon=":material/check_circle:", color="green")
        st.caption(f"Модель: **{health['model']}**")
    else:
        st.badge("API недоступний", icon=":material/error:", color="red")
        st.caption(f"Запустіть `python app.py` або `start.bat` ({API_URL})")
        if st.button("Перевірити ще раз", icon=":material/refresh:", width="stretch"):
            st.rerun()

    st.subheader("Дані", icon=":material/database:")
    uploaded = st.file_uploader(
        "Завантажити дані клієнтів", type=["csv"],
        help="CSV у форматі Telco Customer Churn. Стовпець Churn необов'язковий.",
    )
    if uploaded is not None:
        try:
            st.session_state.custom_customers = score_uploaded(uploaded.getvalue())
        except (ValueError, requests.RequestException) as e:
            st.session_state.custom_customers = None
            st.error(f"Не вдалося обробити файл: {e}", icon=":material/error:")
    else:
        st.session_state.custom_customers = None
    source = "ваш файл" if is_custom() else "вбудований Telco"
    st.caption(f"Джерело: **{source}** · {len(customers()):,} клієнтів".replace(",", " "))

page.run()
