"""Streamlit інтерфейс системи прогнозування попиту."""
import streamlit as st

from common import API_URL, MODEL_LABELS, api_health

st.set_page_config(page_title="Прогноз попиту", page_icon=":material/storefront:", layout="wide")

page = st.navigation(
    [
        st.Page("app_pages/forecast.py", title="Прогноз", icon=":material/query_stats:", default=True),
        st.Page("app_pages/sales.py", title="Аналіз продажів", icon=":material/bar_chart:"),
        st.Page("app_pages/model.py", title="Якість моделі", icon=":material/insights:"),
        st.Page("app_pages/about.py", title="Про проєкт", icon=":material/info:"),
    ],
    position="top",
)

with st.sidebar:
    st.header("Demand AI", icon=":material/storefront:")
    st.caption("Прогнозування попиту в рітейлі · Проєкт 2")
    health = api_health()
    if health:
        st.badge("API онлайн", icon=":material/check_circle:", color="green")
        st.caption(f"Модель: **{MODEL_LABELS.get(health['model'], health['model'])}**")
        st.caption(f"Прогноз до **{health['forecast_end']}**")
    else:
        st.badge("API недоступний", icon=":material/error:", color="red")
        st.caption(f"Запустіть `python app.py` або `start.bat` ({API_URL})")
        if st.button("Перевірити ще раз", icon=":material/refresh:", width="stretch"):
            st.rerun()

page.run()
