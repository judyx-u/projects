import altair as alt
import pandas as pd
import streamlit as st

from common import MONTHS, WEEKDAYS, compact, label, load_calendar, load_series, load_stores

series = load_series()
cal = load_calendar()
stores = load_stores()

st.title("Аналіз продажів", icon=":material/bar_chart:")
st.caption("Corporación Favorita (Еквадор): 54 магазини, 33 категорії товарів, щоденні продажі з січня 2015 до серпня 2017.")

years = sorted(series["date"].dt.year.unique())
picked = st.pills("Роки", years, selection_mode="multi", default=years, key="sales_years") or years
series = series[series["date"].dt.year.isin(picked)]

total = series[series["level"] == "total"].merge(cal, on="date")
total = total[total["closed"] == 0]
fam = series[series["level"] == "family"]
store = series[series["level"] == "store"].merge(stores[["name", "city", "type", "cluster"]], on="name")

# --- KPI -----------------------------------------------------------------------
best_dow = total.groupby(total["date"].dt.dayofweek)["sales"].mean().idxmax()
with st.container(horizontal=True):
    st.metric("Продано всього", compact(total["sales"].sum()), icon=":material/shopping_cart:", border=True)
    st.metric("У середньому за день", compact(total["sales"].mean()), icon=":material/today:", border=True)
    st.metric("Найсильніший день", WEEKDAYS[best_dow], icon=":material/event_available:", border=True)
    st.metric("Товарів на акції / день", compact(total["onpromotion"].mean()), icon=":material/sell:", border=True)
    st.metric("Магазинів · категорій", f"{store['name'].nunique()} · {fam['name'].nunique()}", icon=":material/store:", border=True)

# --- Динаміка ----------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Динаміка продажів мережі", icon=":material/show_chart:")
    trend = total.assign(rolling=total["sales"].rolling(28, min_periods=7).mean())
    daily = alt.Chart(trend).mark_line(strokeWidth=1, opacity=0.35).encode(
        x=alt.X("date:T", title=None), y=alt.Y("sales:Q", title="Продажі за день, од.", axis=alt.Axis(format="~s")),
        tooltip=[alt.Tooltip("date:T", title="Дата", format="%d.%m.%Y"), alt.Tooltip("sales:Q", title="Продажі", format=",.0f"),
                 alt.Tooltip("holiday_name:N", title="Свято")],
    )
    smooth = alt.Chart(trend).mark_line(strokeWidth=3).encode(x="date:T", y="rolling:Q")
    quake = alt.Chart(pd.DataFrame({"a": [pd.Timestamp("2016-04-16")], "b": [pd.Timestamp("2016-05-15")]})).mark_rect(
        opacity=0.15, color="#E11D48").encode(x="a:T", x2="b:T")
    st.altair_chart((quake + daily + smooth).properties(height=340), alt="Щоденні продажі мережі та 28-денне середнє")
    st.caption("Тонка лінія — щоденні продажі, товста — середнє за 28 днів. Червона смуга — наслідки землетрусу "
               "16 квітня 2016 року: сплеск попиту на товари першої потреби.")

c1, c2 = st.columns(2, gap="medium")
with c1, st.container(border=True, height="stretch"):
    st.subheader("Найбільші категорії", icon=":material/category:")
    by_fam = fam.groupby("label", as_index=False)["sales"].sum().sort_values("sales", ascending=False)
    by_fam["share"] = by_fam["sales"] / by_fam["sales"].sum()
    chart = alt.Chart(by_fam.head(12)).mark_bar(cornerRadiusEnd=5).encode(
        y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("share:Q", title="Частка продажів", axis=alt.Axis(format="%")),
        color=alt.Color("share:Q", legend=None, scale=alt.Scale(scheme="blues")),
        tooltip=[alt.Tooltip("label:N", title="Категорія"), alt.Tooltip("share:Q", title="Частка", format=".1%"),
                 alt.Tooltip("sales:Q", title="Продажі", format=",.0f")],
    )
    st.altair_chart(chart.properties(height=380), alt="Топ-12 категорій за часткою продажів")
    st.caption(f"Три найбільші категорії дають **{by_fam['share'].head(3).sum():.0%}** усіх продажів.")

with c2, st.container(border=True, height="stretch"):
    st.subheader("Тижнева та річна сезонність", icon=":material/grid_on:")
    heat = total.assign(dow=total["date"].dt.dayofweek, month=total["date"].dt.month) \
        .groupby(["month", "dow"], as_index=False)["sales"].mean()
    heat["day"], heat["mon"] = heat["dow"].map(lambda d: WEEKDAYS[d]), heat["month"].map(lambda m: MONTHS[m - 1])
    chart = alt.Chart(heat).mark_rect(cornerRadius=3).encode(
        x=alt.X("mon:N", sort=MONTHS, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("day:N", sort=WEEKDAYS, title=None),
        color=alt.Color("sales:Q", title="Сер. продажі", scale=alt.Scale(scheme="blues"), legend=alt.Legend(format="~s", orient="bottom")),
        tooltip=[alt.Tooltip("mon:N", title="Місяць"), alt.Tooltip("day:N", title="День"),
                 alt.Tooltip("sales:Q", title="Середні продажі", format=",.0f")],
    )
    st.altair_chart(chart.properties(height=380), alt="Теплова карта середніх продажів за місяцями та днями тижня")
    st.caption("Вихідні стабільно сильніші за будні, грудень — пік року.")

c3, c4 = st.columns(2, gap="medium")
with c3, st.container(border=True, height="stretch"):
    st.subheader("Ефект дня зарплати", icon=":material/payments:")
    by_dom = total.groupby(total["date"].dt.day)["sales"].mean().rename_axis("dom").reset_index()
    by_dom["index"] = by_dom["sales"] / by_dom["sales"].mean() - 1
    chart = alt.Chart(by_dom).mark_bar(cornerRadius=3).encode(
        x=alt.X("dom:O", title="День місяця", axis=alt.Axis(labelAngle=0, values=[1, 5, 10, 15, 20, 25, 31])),
        y=alt.Y("index:Q", title="Відхилення від середнього", axis=alt.Axis(format="+%")),
        color=alt.condition("datum.index > 0", alt.value("#1D4ED8"), alt.value("#94A3B8")),
        tooltip=[alt.Tooltip("dom:O", title="День місяця"), alt.Tooltip("index:Q", title="Відхилення", format="+.1%")],
    )
    st.altair_chart(chart, alt="Відхилення продажів від середнього за днями місяця")
    st.caption("У державному секторі Еквадору зарплату платять 15-го та в останній день місяця — "
               "після цих дат продажі зростають.")

with c4, st.container(border=True, height="stretch"):
    st.subheader("Промоакції та продажі", icon=":material/sell:")
    options = list(by_fam["label"].head(10))
    pick = st.selectbox("Категорія", options, key="sales_promo_family")
    one = fam[(fam["label"] == pick) & (fam["sales"] > 0)]
    pts = alt.Chart(one).mark_circle(size=22, opacity=0.4).encode(
        x=alt.X("onpromotion:Q", title="Товарів на акції за день"),
        y=alt.Y("sales:Q", title="Продажі, од.", axis=alt.Axis(format="~s"), scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("date:T", title="Дата", format="%d.%m.%Y"), alt.Tooltip("onpromotion:Q", title="На акції"),
                 alt.Tooltip("sales:Q", title="Продажі", format=",.0f")],
    )
    fit = pts.transform_loess("onpromotion", "sales", bandwidth=0.6).mark_line(color="#F59E0B", strokeWidth=3)
    st.altair_chart(pts + fit, alt="Зв'язок кількості акційних товарів і продажів у категорії")
    st.caption(f"Кореляція: **{one['onpromotion'].corr(one['sales']):.2f}**. Частина зв'язку — спільний "
               "тренд: і акцій, і продажів з роками більшає.")

c5, c6 = st.columns(2, gap="medium")
with c5, st.container(border=True, height="stretch"):
    st.subheader("Продажі за містами", icon=":material/location_city:")
    by_city = store.groupby("city").agg(sales=("sales", "sum"), stores=("name", "nunique")).reset_index()
    by_city["per_store"] = by_city["sales"] / by_city["stores"]
    chart = alt.Chart(by_city.sort_values("sales", ascending=False).head(10)).mark_bar(cornerRadiusEnd=5).encode(
        y=alt.Y("city:N", sort="-x", title=None),
        x=alt.X("sales:Q", title="Продажі, од.", axis=alt.Axis(format="~s")),
        color=alt.Color("stores:Q", title="Магазинів", scale=alt.Scale(scheme="blues"), legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("city:N", title="Місто"), alt.Tooltip("sales:Q", title="Продажі", format=",.0f"),
                 alt.Tooltip("stores:Q", title="Магазинів")],
    )
    st.altair_chart(chart.properties(height=340), alt="Топ-10 міст за продажами")
    st.caption("Кіто — столиця й головний ринок мережі: там найбільше магазинів.")

with c6, st.container(border=True, height="stretch"):
    st.subheader("Свята проти звичайних днів", icon=":material/celebration:")
    hol = total.assign(kind=total["holiday"].map({1: "Свято", 0: "Звичайний день"}),
                       weekend=total["date"].dt.dayofweek.ge(5).map({True: "Вихідні", False: "Будні"}))
    by_h = hol.groupby(["weekend", "kind"], as_index=False)["sales"].mean()
    chart = alt.Chart(by_h).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("weekend:N", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="kind:N",
        y=alt.Y("sales:Q", title="Середні продажі за день, од.", axis=alt.Axis(format="~s")),
        color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("weekend:N", title="Тип дня"), alt.Tooltip("kind:N", title="Свято"),
                 alt.Tooltip("sales:Q", title="Середні продажі", format=",.0f")],
    )
    st.altair_chart(chart.properties(height=340), alt="Середні продажі у свята та звичайні дні")
    st.caption("Порівняння окремо для буднів і вихідних, щоб ефект свята не змішувався з ефектом дня тижня.")
