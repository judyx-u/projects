import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from common import load_housing, map_style, money, price_colors

df_all = load_housing()

st.title("Огляд ринку", icon=":material/map:")
st.caption("Дослідження датасету California Housing: 19 648 кварталів, ціни у доларах США.")

# --- Фільтри -----------------------------------------------------------------
with st.container(border=True):
    f1, f2, f3 = st.columns([3, 2, 2], gap="medium")
    regions = ["Уся Каліфорнія", "Затока Сан-Франциско", "Південна Каліфорнія", "Північ і центр"]
    region = f1.segmented_control("Регіон", regions, default="Уся Каліфорнія", key="mkt_region")
    price_range = f2.slider("Ціна, $ тис.", 0, 500, (0, 500), step=10, key="mkt_price")
    income_range = f3.slider("Медіанний дохід, $ тис.", 0, 150, (0, 150), step=5, key="mkt_income")

df = df_all[
    df_all["price"].between(price_range[0] * 1000, price_range[1] * 1000)
    & df_all["income"].between(income_range[0] * 1000, income_range[1] * 1000)
]
if region and region != "Уся Каліфорнія":
    df = df[df["region"] == region]

if df.empty:
    st.warning("За такими фільтрами немає жодного кварталу.", icon=":material/filter_alt_off:")
    st.stop()

# --- KPI -----------------------------------------------------------------------
with st.container(horizontal=True):
    st.metric("Кварталів", f"{len(df):,}".replace(",", " "), icon=":material/apartment:", border=True)
    st.metric("Медіанна ціна", money(df["price"].median()), icon=":material/payments:", border=True)
    st.metric("Медіанний дохід", money(df["income"].median()), icon=":material/account_balance_wallet:", border=True)
    st.metric("Середній вік будинків", f"{df['HouseAge'].mean():.0f} р.", icon=":material/history:", border=True)
    st.metric("Ціна / дохід", f"{(df['price'] / df['income']).median():.1f}×", icon=":material/balance:", border=True,
              help="Скільки річних доходів коштує медіанний будинок")

# --- 3D-карта -----------------------------------------------------------------------
with st.container(border=True):
    st.subheader("3D-карта цін", icon=":material/view_in_ar:")
    st.caption("Висота й колір стовпчика — середня ціна кварталів у комірці ~8 км. "
               "Покрутіть карту правою кнопкою миші.")
    cell = 0.08  # градусів
    grid = (
        df.assign(gy=(df["Latitude"] / cell).round(), gx=(df["Longitude"] / cell).round())
        .groupby(["gy", "gx"])
        .agg(Latitude=("Latitude", "mean"), Longitude=("Longitude", "mean"), price=("price", "mean"), n=("price", "size"))
        .reset_index()
    )
    grid["color"] = price_colors(grid["price"], alpha=220)
    grid["price_fmt"] = grid["price"].map(money)
    layer = pdk.Layer(
        "ColumnLayer",
        data=grid[["Longitude", "Latitude", "price", "n", "color", "price_fmt"]],
        get_position=["Longitude", "Latitude"],
        get_elevation="price",
        elevation_scale=0.08,
        radius=3200,
        get_fill_color="color",
        extruded=True,
        pickable=True,
    )
    view = pdk.ViewState(
        latitude=float(df["Latitude"].mean()), longitude=float(df["Longitude"].mean()),
        zoom=5.3 if region in (None, "Уся Каліфорнія") else 7, pitch=50, bearing=-20,
    )
    st.pydeck_chart(
        pdk.Deck(layers=[layer], initial_view_state=view, map_style=map_style(),
                 tooltip={"html": "Середня ціна: <b>{price_fmt}</b><br/>Кварталів: {n}"}),
        height=520, alt="Тривимірна карта середніх цін на нерухомість по комірках",
    )

sample = df.sample(min(len(df), 4000), random_state=1)

c1, c2 = st.columns(2, gap="medium")
with c1, st.container(border=True, height="stretch"):
    st.subheader("Розподіл цін", icon=":material/equalizer:")
    chart = alt.Chart(df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("price:Q", bin=alt.Bin(maxbins=40), title="Ціна, $", axis=alt.Axis(format="~s")),
        y=alt.Y("count():Q", title="Кварталів"),
        color=alt.Color("region:N", title="Регіон", legend=alt.Legend(orient="bottom")),
        tooltip=["region:N", alt.Tooltip("count():Q", title="Кварталів")],
    )
    st.altair_chart(chart, alt="Гістограма цін за регіонами")

with c2, st.container(border=True, height="stretch"):
    st.subheader("Дохід vs ціна", icon=":material/scatter_plot:")
    chart = alt.Chart(sample).mark_circle(size=18, opacity=0.45).encode(
        x=alt.X("income:Q", title="Медіанний дохід, $", axis=alt.Axis(format="~s")),
        y=alt.Y("price:Q", title="Ціна, $", axis=alt.Axis(format="~s")),
        color=alt.Color("region:N", title="Регіон", legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("income:Q", format="$,.0f", title="Дохід"),
                 alt.Tooltip("price:Q", format="$,.0f", title="Ціна"), "region:N"],
    )
    trend = alt.Chart(sample).transform_loess("income", "price", bandwidth=0.4).mark_line(
        color="#E11D48", strokeWidth=3).encode(x="income:Q", y="price:Q")
    st.altair_chart(chart + trend, alt="Діаграма розсіювання доходу та ціни з трендом")

c3, c4 = st.columns(2, gap="medium")
with c3, st.container(border=True, height="stretch"):
    st.subheader("Ціна за віком будинків", icon=":material/timeline:")
    by_age = df.groupby("HouseAge", as_index=False)["price"].median()
    chart = alt.Chart(by_age).mark_area(line={"strokeWidth": 2.5}, opacity=0.25, interpolate="monotone").encode(
        x=alt.X("HouseAge:Q", title="Вік будинків, років"),
        y=alt.Y("price:Q", title="Медіанна ціна, $", axis=alt.Axis(format="~s"), scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("HouseAge:Q", title="Вік"), alt.Tooltip("price:Q", format="$,.0f", title="Ціна")],
    )
    st.altair_chart(chart, alt="Медіанна ціна залежно від віку будинків")

with c4, st.container(border=True, height="stretch"):
    st.subheader("Ціна за відстанню до мегаполіса", icon=":material/route:")
    bins = [0, 10, 25, 50, 100, 200, 1000]
    labels = ["< 10 км", "10–25", "25–50", "50–100", "100–200", "> 200 км"]
    by_dist = (
        df.assign(bucket=pd.cut(df["dist_city_km"], bins=bins, labels=labels))
        .groupby("bucket", observed=True, as_index=False)["price"].median()
    )
    chart = alt.Chart(by_dist).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("bucket:N", sort=labels, title="Відстань до найближчого з LA / SF / SD / SJ"),
        y=alt.Y("price:Q", title="Медіанна ціна, $", axis=alt.Axis(format="~s")),
        color=alt.Color("price:Q", legend=None, scale=alt.Scale(scheme="tealblues")),
        tooltip=[alt.Tooltip("bucket:N", title="Відстань"), alt.Tooltip("price:Q", format="$,.0f", title="Ціна")],
    )
    st.altair_chart(chart, alt="Медіанна ціна залежно від відстані до великого міста")

with st.container(border=True):
    st.subheader("Порівняння регіонів", icon=":material/compare_arrows:")
    by_region = df_all.groupby("region").agg(
        Кварталів=("price", "size"), price=("price", "median"), income=("income", "median"),
        HouseAge=("HouseAge", "mean"), AveRooms=("AveRooms", "median"),
    ).reset_index()
    st.dataframe(
        by_region, hide_index=True,
        column_config={
            "region": "Регіон",
            "price": st.column_config.ProgressColumn("Медіанна ціна", format="$%d", min_value=0,
                                                     max_value=float(by_region["price"].max())),
            "income": st.column_config.NumberColumn("Медіанний дохід", format="$%d"),
            "HouseAge": st.column_config.NumberColumn("Сер. вік", format="%.0f р."),
            "AveRooms": st.column_config.NumberColumn("Кімнат", format="%.1f"),
        },
        alt="Зведена таблиця по регіонах",
    )

with st.expander("Сирі дані", icon=":material/table_view:"):
    st.dataframe(
        df[["region", "price", "income", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup",
            "Latitude", "Longitude"]],
        hide_index=True,
        column_config={"price": st.column_config.NumberColumn("Ціна", format="$%d"),
                       "income": st.column_config.NumberColumn("Дохід", format="$%d")},
        alt="Відфільтровані дані кварталів",
    )
    st.download_button("Завантажити CSV", df.to_csv(index=False).encode("utf-8-sig"), "housing_filtered.csv",
                       "text/csv", icon=":material/download:")
