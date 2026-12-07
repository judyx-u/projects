import altair as alt
import pandas as pd
import requests
import streamlit as st

from common import (LEVELS, MODEL_LABELS, SCENARIO_LABELS, WEEKDAYS, api_forecast, compact, label, load_calendar,
                    load_report, load_series, num, series_names)

st.title("Прогноз попиту", icon=":material/query_stats:")
st.caption("Прогноз продажів мережі супермаркетів на найближчі 16 днів з урахуванням сезонності, свят і промоакцій.")

# --- Параметри -----------------------------------------------------------------
with st.container(border=True):
    p1, p2, p3 = st.columns([3, 3, 2], gap="medium")
    level = p1.segmented_control("Рівень", list(LEVELS), default="total", format_func=LEVELS.get, key="fc_level") or "total"
    if level == "total":
        name = "Уся мережа"
        p2.selectbox("Ряд", ["Уся мережа"], disabled=True, key="fc_name_total")
    else:
        name = p2.selectbox(LEVELS[level], series_names(level), format_func=label, key=f"fc_name_{level}")
    horizon = p3.slider("Горизонт, днів", 1, 16, 16, key="fc_horizon")
    scenario = st.select_slider(
        "Сценарій промоакцій: кількість товарів на акції відносно плану", list(SCENARIO_LABELS), value="base",
        format_func=SCENARIO_LABELS.get, key="fc_scenario",
    )

try:
    data = api_forecast(level, name, horizon, scenario)
    base = data if scenario == "base" else api_forecast(level, name, horizon, "base")
except (requests.RequestException, ValueError) as e:
    st.error(f"Не вдалося отримати прогноз: {e}", icon=":material/cloud_off:")
    st.stop()

summary = data["summary"]
fc = pd.DataFrame(data["forecast"]).assign(date=lambda d: pd.to_datetime(d["date"]))
hist = pd.DataFrame(data["history"]).assign(date=lambda d: pd.to_datetime(d["date"]))
cal = load_calendar()
fc = fc.merge(cal[["date", "holiday", "holiday_name", "payday"]], on="date", how="left")

# --- Ключові показники -----------------------------------------------------------
with st.container(horizontal=True):
    st.metric(f"Прогноз на {horizon} дн.", compact(summary["total_forecast"]),
              f"{summary['change_pct']:+.1f}%" if summary["change_pct"] is not None else None,
              delta_description=f"до попередніх {horizon} дн.", icon=":material/shopping_cart:", border=True)
    st.metric("Середньоденний попит", compact(summary["total_forecast"] / horizon), icon=":material/today:", border=True)
    peak = pd.Timestamp(summary["peak_date"])
    st.metric("Піковий день", f"{WEEKDAYS[peak.dayofweek]}, {peak:%d.%m}", icon=":material/trending_up:", border=True,
              help=f"Очікувані продажі: {num(summary['peak_value'])} од.")
    st.metric("Рекомендований запас", compact(summary["recommended_stock"]), icon=":material/inventory_2:", border=True,
              help="Сума верхніх меж 80% інтервалу: покриває попит у 9 випадках із 10")
    if scenario != "base":
        diff = summary["total_forecast"] / base["summary"]["total_forecast"] - 1
        st.metric("Ефект промо", f"{diff:+.1%}", icon=":material/sell:", border=True,
                  help="Зміна прогнозу відносно планового рівня акцій")

# --- Графік ------------------------------------------------------------------------
with st.container(border=True):
    st.subheader(f"{label(name)}: історія та прогноз", icon=":material/show_chart:")
    hist_line = alt.Chart(hist).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%d.%m")),
        y=alt.Y("sales:Q", title="Продажі, од.", axis=alt.Axis(format="~s")),
        tooltip=[alt.Tooltip("date:T", title="Дата", format="%d.%m.%Y"), alt.Tooltip("sales:Q", title="Продажі", format=",.0f")],
    )
    # З'єднуємо останню точку історії з прогнозом, щоб лінія не розривалась
    joint = pd.concat([hist.tail(1).rename(columns={"sales": "forecast"})[["date", "forecast"]], fc[["date", "forecast"]]])
    band = alt.Chart(fc).mark_area(opacity=0.18, color="#F59E0B").encode(x="date:T", y="lower:Q", y2="upper:Q")
    fc_line = alt.Chart(joint).mark_line(strokeWidth=3, color="#F59E0B").encode(x="date:T", y="forecast:Q")
    fc_pts = alt.Chart(fc).mark_circle(size=55, color="#F59E0B").encode(
        x="date:T", y="forecast:Q",
        tooltip=[alt.Tooltip("date:T", title="Дата", format="%d.%m.%Y"), alt.Tooltip("forecast:Q", title="Прогноз", format=",.0f"),
                 alt.Tooltip("lower:Q", title="Нижня межа", format=",.0f"), alt.Tooltip("upper:Q", title="Верхня межа", format=",.0f"),
                 alt.Tooltip("onpromotion:Q", title="Товарів на акції", format=",.0f")],
    )
    layers = [band, hist_line, fc_line, fc_pts]
    holidays = fc[fc["holiday"] == 1]
    if not holidays.empty:
        layers.append(alt.Chart(holidays).mark_rule(strokeDash=[4, 4], color="#E11D48").encode(
            x="date:T", tooltip=[alt.Tooltip("holiday_name:N", title="Свято")]))
    if scenario != "base":
        base_fc = pd.DataFrame(base["forecast"]).assign(date=lambda d: pd.to_datetime(d["date"]))
        layers.append(alt.Chart(base_fc).mark_line(strokeDash=[5, 4], strokeWidth=2, color="#94A3B8").encode(x="date:T", y="forecast:Q"))
    st.altair_chart(alt.layer(*layers).properties(height=380), alt="Графік історії продажів і прогнозу з довірчим інтервалом")
    note = "Синя лінія — факт, помаранчева — прогноз, смуга — 80% інтервал."
    if scenario != "base":
        note += " Сірий пунктир — прогноз за плановим рівнем акцій."
    if not holidays.empty:
        note += " Червоний пунктир — державне свято."
    st.caption(note + f" Модель: {MODEL_LABELS.get(data['model'], data['model'])}.")

c1, c2 = st.columns([3, 2], gap="medium")
with c1, st.container(border=True, height="stretch"):
    head, action = st.columns([3, 1], vertical_alignment="center")
    head.subheader("Прогноз по днях", icon=":material/calendar_month:")
    table = fc.assign(
        weekday=fc["date"].dt.dayofweek.map(lambda d: WEEKDAYS[d]),
        event=[" · ".join(x for x in (h, "день зарплати" if p else "") if x) for h, p in zip(fc["holiday_name"].fillna(""), fc["payday"])],
    )[["date", "weekday", "forecast", "lower", "upper", "onpromotion", "event"]]
    with action, st.container(horizontal=True, horizontal_alignment="right"):
        st.download_button("CSV", table.to_csv(index=False).encode("utf-8-sig"), "forecast.csv", "text/csv", icon=":material/download:")
    st.dataframe(
        table, hide_index=True, height=420,
        column_config={
            "date": st.column_config.DateColumn("Дата", format="DD.MM.YYYY"),
            "weekday": "День",
            "forecast": st.column_config.ProgressColumn("Прогноз", format="%d", min_value=0, max_value=float(fc["upper"].max())),
            "lower": st.column_config.NumberColumn("Мін.", format="%d"),
            "upper": st.column_config.NumberColumn("Макс.", format="%d"),
            "onpromotion": st.column_config.NumberColumn("На акції", format="%d"),
            "event": "Подія",
        },
        alt="Таблиця прогнозу по днях",
    )

with c2, st.container(border=True, height="stretch"):
    st.subheader("Попит за днями тижня", icon=":material/date_range:")
    by_dow = fc.assign(dow=fc["date"].dt.dayofweek).groupby("dow", as_index=False)["forecast"].mean()
    by_dow["day"] = by_dow["dow"].map(lambda d: WEEKDAYS[d])
    chart = alt.Chart(by_dow).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("day:N", sort=WEEKDAYS, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("forecast:Q", title="Середній прогноз, од.", axis=alt.Axis(format="~s")),
        color=alt.Color("forecast:Q", legend=None, scale=alt.Scale(scheme="blues")),
        tooltip=[alt.Tooltip("day:N", title="День"), alt.Tooltip("forecast:Q", title="Прогноз", format=",.0f")],
    )
    st.altair_chart(chart.properties(height=380), alt="Середній прогнозований попит за днями тижня")
    top = by_dow.loc[by_dow["forecast"].idxmax(), "day"]
    st.caption(f"Найбільший попит очікується в **{top}** — плануйте поставки й персонал заздалегідь.")

# --- Огляд категорій -------------------------------------------------------------
if level == "total":
    with st.container(border=True):
        st.subheader("Що продаватиметься найбільше", icon=":material/category:")
        all_fc = load_report("forecasts.csv")
        fam = all_fc[(all_fc["level"] == "family") & (all_fc["scenario"] == scenario)]
        fam = fam[fam["date"].isin(fc["date"])].groupby("name", as_index=False)["forecast"].sum()
        s = load_series()
        prev = s[(s["level"] == "family") & (s["date"] > s["date"].max() - pd.Timedelta(days=horizon))].groupby("name")["sales"].sum()
        fam["change"] = fam["forecast"] / fam["name"].map(prev).replace(0, float("nan")) - 1
        fam["label"] = fam["name"].map(label)
        fam = fam.sort_values("forecast", ascending=False).head(12)
        st.dataframe(
            fam[["label", "forecast", "change"]], hide_index=True,
            column_config={
                "label": "Категорія",
                "forecast": st.column_config.ProgressColumn(f"Прогноз на {horizon} дн., од.", format="%d", min_value=0,
                                                            max_value=float(fam["forecast"].max())),
                "change": st.column_config.NumberColumn(f"Зміна до попередніх {horizon} дн.", format="percent"),
            },
            alt="Топ-12 категорій за прогнозованим попитом",
        )
