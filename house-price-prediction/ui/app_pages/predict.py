import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

from common import API_URL, PRESETS, load_housing, map_style, money, predict, price_colors
from src.features import haversine_km

FIELDS = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
SENSITIVITY = {
    "Дохід": ("MedInc", np.linspace(1, 12, 23), "Медіанний дохід, x$10 000"),
    "Вік будинків": ("HouseAge", np.arange(2, 53, 2), "Вік будинків, років"),
    "Кімнати": ("AveRooms", np.linspace(2, 10, 17), "Кімнат на домогосподарство"),
    "Мешканці": ("AveOccup", np.linspace(1, 6, 21), "Мешканців на домогосподарство"),
}

df = load_housing()

# --- Стан сторінки ---------------------------------------------------------
if "f_MedInc" not in st.session_state:
    for k, v in PRESETS["Сан-Франциско"].items():
        st.session_state[f"f_{k}"] = v
st.session_state.setdefault("history", [])
st.session_state.setdefault("result", None)


def apply_preset():
    name = st.session_state.preset
    if name:
        for k, v in PRESETS[name].items():
            st.session_state[f"f_{k}"] = v


@st.cache_data(show_spinner=False)
def base_map_data():
    d = df[["Latitude", "Longitude", "price"]].copy()
    d["color"] = price_colors(d["price"], alpha=110)
    d["price_fmt"] = d["price"].map(money)
    return d


@st.cache_data(ttl=600, show_spinner=False)
def sensitivity_curve(payload_items: tuple, field: str, values: tuple):
    base = dict(payload_items)
    records = [{**base, field: float(v)} for v in values]
    resp = requests.post(f"{API_URL}/predict/batch", json=records, timeout=15)
    resp.raise_for_status()
    return pd.DataFrame({"value": values, "price": [p["predicted_price"] for p in resp.json()["predictions"]]})


def render_map(lat, lon, neighbors=None):
    layers = [
        pdk.Layer(
            "ScatterplotLayer", data=base_map_data(), get_position=["Longitude", "Latitude"],
            get_fill_color="color", get_radius=900, radius_min_pixels=1.5, pickable=True,
        )
    ]
    if neighbors is not None:
        layers.append(pdk.Layer(
            "ScatterplotLayer", data=neighbors, get_position=["Longitude", "Latitude"],
            get_fill_color=[255, 255, 255, 230], get_line_color=[15, 118, 110, 255], stroked=True,
            line_width_min_pixels=2, get_radius=1500, radius_min_pixels=5, pickable=True,
        ))
    layers.append(pdk.Layer(
        "ScatterplotLayer", data=pd.DataFrame({"Latitude": [lat], "Longitude": [lon], "price_fmt": ["Ваш об'єкт"]}),
        get_position=["Longitude", "Latitude"], get_fill_color=[15, 118, 110, 255],
        get_line_color=[255, 255, 255, 255], stroked=True, line_width_min_pixels=3,
        get_radius=3000, radius_min_pixels=9, pickable=True,
    ))
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=8 if neighbors is not None else 6.5, pitch=0),
        tooltip={"text": "{price_fmt}"},
        map_style=map_style(),
    )
    st.pydeck_chart(deck, height=430, alt="Карта районів Каліфорнії, розфарбована за ціною, з обраним об'єктом")


# --- Заголовок і пресети -----------------------------------------------------
st.title("Оцінка вартості нерухомості", icon=":material/real_estate_agent:")
st.caption(
    "Задайте характеристики району та житла — модель (ансамбль XGBoost + LightGBM) миттєво оцінить ринкову вартість."
)

st.pills(
    "Швидкий вибір району", list(PRESETS), key="preset", on_change=apply_preset,
    help="Заповнює форму типовими значеннями для обраного міста",
)

form_col, out_col = st.columns([5, 7], gap="large")

with form_col:
    with st.form("predict_form", border=True):
        st.subheader("Локація", icon=":material/location_on:")
        st.slider("Широта", 32.5, 42.0, key="f_Latitude", step=0.01)
        st.slider("Довгота", -124.4, -114.3, key="f_Longitude", step=0.01)

        st.subheader("Район", icon=":material/groups:")
        st.slider("Медіанний дохід, x$10 000", 0.5, 15.0, key="f_MedInc", step=0.1,
                  help="Медіанний річний дохід домогосподарства в кварталі")
        c1, c2 = st.columns(2)
        c1.number_input("Населення кварталу", 3.0, 35000.0, key="f_Population", step=50.0)
        c2.number_input("Мешканців на домогосподарство", 0.7, 10.0, key="f_AveOccup", step=0.1)

        st.subheader("Житло", icon=":material/home:")
        st.slider("Вік будинків, років", 1.0, 52.0, key="f_HouseAge", step=1.0)
        c3, c4 = st.columns(2)
        c3.number_input("Кімнат", 1.0, 15.0, key="f_AveRooms", step=0.1)
        c4.number_input("Спалень", 0.5, 5.0, key="f_AveBedrms", step=0.05)

        submitted = st.form_submit_button(
            "Оцінити вартість", type="primary", icon=":material/auto_awesome:", width="stretch"
        )

if submitted:
    payload = {f: float(st.session_state[f"f_{f}"]) for f in FIELDS}
    try:
        with st.spinner("Модель рахує…"):
            result = predict(payload)
        st.session_state.result = {"payload": payload, **result}
        st.session_state.history.insert(0, {**payload, "Оцінка": result["predicted_price"]})
        st.toast(f"Оцінка готова: {money(result['predicted_price'])}", icon=":material/check_circle:")
    except (requests.RequestException, ValueError) as e:
        st.session_state.result = None
        form_col.error(f"Не вдалося отримати прогноз: {e}", icon=":material/error:")

res = st.session_state.result

with out_col:
    if res is None:
        with st.container(border=True):
            st.subheader("Карта ринку", icon=":material/map:")
            st.caption("Кожна точка — квартал. Колір: :blue[дешевше] → :orange[середньо] → :red[дорожче]. "
                       "Бірюзовий маркер — обрана локація.")
            render_map(st.session_state.f_Latitude, st.session_state.f_Longitude)
        st.info("Заповніть форму та натисніть **Оцінити вартість**.", icon=":material/touch_app:")
    else:
        p = res["payload"]
        price = res["predicted_price"]
        market_median = df["price"].median()
        percentile = (df["price"] < price).mean()
        dist = haversine_km(df["Latitude"].to_numpy(), df["Longitude"].to_numpy(), p["Latitude"], p["Longitude"])
        neighbors = df.assign(dist_km=dist).nsmallest(10, "dist_km")
        neighbors["price_fmt"] = neighbors["price"].map(money)
        neigh_mean = neighbors["price"].mean()

        if percentile < 0.25:
            segment, seg_color = "Бюджетний сегмент", "blue"
        elif percentile < 0.75:
            segment, seg_color = "Середній сегмент", "green"
        elif percentile < 0.95:
            segment, seg_color = "Преміум сегмент", "orange"
        else:
            segment, seg_color = "Люкс сегмент", "violet"

        with st.container(border=True):
            st.subheader("Результат оцінки", icon=":material/sell:")
            with st.container(horizontal=True):
                st.badge(segment, icon=":material/workspace_premium:", color=seg_color)
                st.badge(f"Дорожче за {percentile:.0%} районів", icon=":material/leaderboard:", color="primary")
            m1, m2, m3 = st.columns(3)
            m1.metric("Прогнозована вартість", money(price),
                      f"{price / market_median - 1:+.0%}", delta_description="від медіани ринку", height="stretch")
            m2.metric("Медіана ринку", money(market_median), height="stretch")
            m3.metric("Середня ціна сусідів", money(neigh_mean),
                      f"{price / neigh_mean - 1:+.0%}", delta_description="ваш об'єкт vs сусіди", height="stretch")
            r = res["price_range"]
            # "$" в markdown відкриває формулу LaTeX, тому екрануємо
            st.caption(f"Діапазон оцінки (±5%): **\\{money(r['min'])} – \\{money(r['max'])}**")

        with st.container(border=True):
            st.subheader("Об'єкт і 10 найближчих районів", icon=":material/near_me:")
            render_map(p["Latitude"], p["Longitude"], neighbors)

if res is not None:
    p, price = res["payload"], res["predicted_price"]

    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True, height="stretch"):
        st.subheader("Місце на ринку", icon=":material/bar_chart:")
        st.caption("Розподіл цін по всіх кварталах Каліфорнії; лінія — ваша оцінка.")
        hist = alt.Chart(df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, opacity=0.85).encode(
            x=alt.X("price:Q", bin=alt.Bin(maxbins=40), title="Ціна, $", axis=alt.Axis(format="~s")),
            y=alt.Y("count():Q", title="Кількість кварталів"),
        )
        rule_df = pd.DataFrame({"price": [price], "label": [money(price)]})
        rule = alt.Chart(rule_df).mark_rule(color="#E11D48", strokeWidth=3).encode(x="price:Q")
        label = alt.Chart(rule_df).mark_text(align="left", dx=6, dy=-120, color="#E11D48", fontWeight="bold").encode(
            x="price:Q", text="label:N"
        )
        st.altair_chart(hist + rule + label, alt="Гістограма цін з позначкою прогнозу")

    with right, st.container(border=True, height="stretch"):
        st.subheader("Що впливає на ціну", icon=":material/tune:")
        choice = st.segmented_control("Змінюваний параметр", list(SENSITIVITY), default="Дохід", key="sens_choice")
        field, values, title = SENSITIVITY[choice or "Дохід"]
        try:
            curve = sensitivity_curve(tuple(sorted(p.items())), field, tuple(float(v) for v in values))
            current = pd.DataFrame({"value": [p[field]], "price": [price]})
            line = alt.Chart(curve).mark_line(strokeWidth=3, interpolate="monotone", point=True).encode(
                x=alt.X("value:Q", title=title),
                y=alt.Y("price:Q", title="Прогноз, $", axis=alt.Axis(format="~s"), scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("value:Q", title=title, format=".1f"), alt.Tooltip("price:Q", title="Ціна", format="$,.0f")],
            )
            dot = alt.Chart(current).mark_point(size=160, filled=True, color="#E11D48").encode(x="value:Q", y="price:Q")
            st.altair_chart(line + dot, alt=f"Залежність прогнозу від параметра {choice}")
            st.caption("Інші параметри зафіксовані; червона точка — поточний об'єкт.")
        except requests.RequestException:
            st.warning("Не вдалося побудувати криву: API недоступний.", icon=":material/cloud_off:")

    with st.container(border=True):
        st.subheader("Найближчі райони", icon=":material/location_city:")
        dist = haversine_km(df["Latitude"].to_numpy(), df["Longitude"].to_numpy(), p["Latitude"], p["Longitude"])
        near = df.assign(dist_km=dist).nsmallest(10, "dist_km")
        st.dataframe(
            near[["dist_km", "price", "income", "HouseAge", "AveRooms", "Population"]],
            hide_index=True,
            column_config={
                "dist_km": st.column_config.NumberColumn("Відстань", format="%.1f км"),
                "price": st.column_config.ProgressColumn(
                    "Фактична ціна", format="$%d", min_value=0, max_value=float(df["price"].max())
                ),
                "income": st.column_config.NumberColumn("Медіанний дохід", format="$%d"),
                "HouseAge": st.column_config.NumberColumn("Вік будинків", format="%d р."),
                "AveRooms": st.column_config.NumberColumn("Кімнат", format="%.1f"),
                "Population": st.column_config.NumberColumn("Населення", format="%d"),
            },
            alt="Таблиця найближчих кварталів з фактичними цінами",
        )

if st.session_state.history:
    with st.container(border=True):
        head, actions = st.columns([3, 2], vertical_alignment="center")
        head.subheader("Історія оцінок", icon=":material/history:")
        hist_df = pd.DataFrame(st.session_state.history)
        with actions, st.container(horizontal=True, horizontal_alignment="right"):
            st.download_button("CSV", hist_df.to_csv(index=False).encode("utf-8-sig"), "history.csv",
                               "text/csv", icon=":material/download:")
            if st.button("Очистити", icon=":material/delete:"):
                st.session_state.history = []
                st.rerun()
        st.dataframe(
            hist_df, hide_index=True,
            column_config={
                "Оцінка": st.column_config.NumberColumn("Оцінка", format="$%d"),
                "MedInc": "Дохід", "HouseAge": "Вік", "AveRooms": "Кімнат", "AveBedrms": "Спалень",
                "Population": "Населення", "AveOccup": "Мешканців", "Latitude": "Широта", "Longitude": "Довгота",
            },
            alt="Історія зроблених оцінок",
        )
