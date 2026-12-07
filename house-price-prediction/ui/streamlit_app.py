"""Streamlit інтерфейс до сервісу оцінки нерухомості."""
import streamlit as st

from common import API_URL, api_health

st.set_page_config(page_title="Оцінка нерухомості", page_icon=":material/home_work:", layout="wide")

page = st.navigation(
    [
        st.Page("app_pages/predict.py", title="Оцінка вартості", icon=":material/calculate:", default=True),
        st.Page("app_pages/market.py", title="Огляд ринку", icon=":material/map:"),
        st.Page("app_pages/model.py", title="Якість моделі", icon=":material/insights:"),
        st.Page("app_pages/about.py", title="Про проєкт", icon=":material/info:"),
    ],
    position="top",
)

with st.sidebar:
    st.header("Estate AI", icon=":material/home_work:")
    st.caption("Прогнозування цін нерухомості · Проєкт 1")
    health = api_health()
    if health:
        st.badge("API онлайн", icon=":material/check_circle:", color="green")
        st.caption(f"Модель: **{health['model']}**")
    else:
        st.badge("API недоступний", icon=":material/error:", color="red")
        st.caption(f"Запустіть `python app.py` або `start.bat` ({API_URL})")
        if st.button("Перевірити ще раз", icon=":material/refresh:", width="stretch"):
            st.rerun()

page.run()
