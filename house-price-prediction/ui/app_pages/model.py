import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import FEATURE_LABELS, MODEL_LABELS, PRICE_UNIT, load_feature_importance, load_metrics, load_test_predictions, money

metrics = load_metrics()
preds = load_test_predictions()
best = metrics.loc[metrics["RMSE"].idxmin()]

st.title("Якість моделі", icon=":material/insights:")
st.caption(
    f"Оцінка на відкладеній тестовій вибірці ({len(preds):,} кварталів, 20% даних). ".replace(",", " ")
    + f"Найкраща модель — **{MODEL_LABELS[best['model']]}**."
)

with st.container(horizontal=True):
    st.metric("R²", f"{best['R2']:.3f}", icon=":material/target:", border=True,
              help="Частка дисперсії цін, яку пояснює модель (1.0 — ідеально)")
    st.metric("RMSE", money(best["RMSE"] * PRICE_UNIT), icon=":material/functions:", border=True,
              help="Корінь середньоквадратичної похибки")
    st.metric("MAE", money(best["MAE"] * PRICE_UNIT), icon=":material/straighten:", border=True,
              help="Середня абсолютна похибка")
    st.metric("Медіанна похибка", f"{best['MedianAPE_%']:.1f}%", icon=":material/percent:", border=True,
              help="Половина прогнозів відхиляється від факту менше ніж на це значення")
    st.metric("У межах ±7%", f"{best['within_7%_share']:.0%}", icon=":material/verified:", border=True,
              help="Частка прогнозів у цільовому коридорі POC (5–7%)")

# --- Порівняння моделей -----------------------------------------------------------
with st.container(border=True):
    st.subheader("Порівняння алгоритмів", icon=":material/leaderboard:")
    metric_opts = {"R²": ("R2", ".3f", False), "RMSE": ("RMSE", ".3f", True), "MAE": ("MAE", ".3f", True),
                   "MAPE, %": ("MAPE_%", ".1f", True), "Медіанна похибка, %": ("MedianAPE_%", ".1f", True)}
    choice = st.segmented_control("Метрика", list(metric_opts), default="R²", key="model_metric")
    col, fmt, lower_better = metric_opts[choice or "R²"]
    cmp = metrics.assign(name=metrics["model"].map(MODEL_LABELS), is_best=metrics["model"] == best["model"])
    bars = alt.Chart(cmp).mark_bar(cornerRadiusEnd=6, height=34).encode(
        y=alt.Y("name:N", title=None, sort=alt.EncodingSortField(col, order="ascending" if lower_better else "descending")),
        x=alt.X(f"{col}:Q", title=choice, scale=alt.Scale(zero=False if col == "R2" else True,
                                                         domain=[0.75, 0.86] if col == "R2" else alt.Undefined)),
        color=alt.condition("datum.is_best", alt.value("#0F766E"), alt.value("#94A3B8")),
        tooltip=["name:N", alt.Tooltip(f"{col}:Q", format=fmt)],
    )
    text = bars.mark_text(align="left", dx=6, fontWeight="bold").encode(text=alt.Text(f"{col}:Q", format=fmt), color=alt.value("#64748B"))
    st.altair_chart((bars + text).properties(height=220), alt="Порівняння моделей за обраною метрикою")
    st.caption("Бірюзовим виділено модель, яка працює в API. "
               + ("Менше — краще." if lower_better else "Більше — краще."))

# --- Прогноз vs факт -----------------------------------------------------------------
model_choice = st.segmented_control(
    "Модель для аналізу", list(MODEL_LABELS), default=best["model"], format_func=MODEL_LABELS.get, key="model_pick"
) or best["model"]

p = preds.assign(
    actual=preds["MedHouseVal"] * PRICE_UNIT,
    predicted=preds[f"pred_{model_choice}"] * PRICE_UNIT,
)
p["error_pct"] = (p["predicted"] - p["actual"]) / p["actual"] * 100

c1, c2 = st.columns(2, gap="medium")
with c1, st.container(border=True, height="stretch"):
    st.subheader("Прогноз vs факт", icon=":material/scatter_plot:")
    sample = p.sample(min(len(p), 2500), random_state=0)
    pts = alt.Chart(sample).mark_circle(size=16, opacity=0.4).encode(
        x=alt.X("actual:Q", title="Фактична ціна, $", axis=alt.Axis(format="~s")),
        y=alt.Y("predicted:Q", title="Прогноз, $", axis=alt.Axis(format="~s")),
        color=alt.Color("error_pct:Q", title="Похибка, %", scale=alt.Scale(scheme="redblue", domain=[-40, 40], reverse=True)),
        tooltip=[alt.Tooltip("actual:Q", format="$,.0f", title="Факт"), alt.Tooltip("predicted:Q", format="$,.0f", title="Прогноз"),
                 alt.Tooltip("error_pct:Q", format="+.1f", title="Похибка, %")],
    )
    diag = alt.Chart(pd.DataFrame({"v": [0, 500_000]})).mark_line(color="#0F766E", strokeDash=[6, 4], strokeWidth=2).encode(x="v:Q", y="v:Q")
    st.altair_chart(pts + diag, alt="Діаграма розсіювання прогнозованих та фактичних цін")
    st.caption("Пунктир — ідеальний прогноз. Синій — модель недооцінює, червоний — переоцінює.")

with c2, st.container(border=True, height="stretch"):
    st.subheader("Розподіл похибок", icon=":material/stacked_bar_chart:")
    lo = (p["error_pct"].clip(-60, 59.9) // 4 * 4)
    bins = lo.value_counts().rename_axis("lo").reset_index(name="n")
    bins["hi"] = bins["lo"] + 4
    bins["zone"] = np.where(bins["lo"].between(-8, 4), "Похибка до ±8%", "Поза коридором")
    hist = alt.Chart(bins).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("lo:Q", title="Похибка прогнозу, %"), x2="hi:Q",
        y=alt.Y("n:Q", title="Кварталів"), y2=alt.datum(0),
        color=alt.Color("zone:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=["Похибка до ±8%", "Поза коридором"], range=["#0F766E", "#94A3B8"])),
        tooltip=[alt.Tooltip("lo:Q", title="Від, %"), alt.Tooltip("hi:Q", title="До, %"), alt.Tooltip("n:Q", title="Кварталів")],
    )
    st.altair_chart(hist, alt="Гістограма відносних похибок прогнозу")
    ape = p["error_pct"].abs()
    with st.container(horizontal=True):
        for t in (5, 10, 20):
            st.metric(f"У межах ±{t}%", f"{(ape <= t).mean():.0%}")

c3, c4 = st.columns(2, gap="medium")
with c3, st.container(border=True, height="stretch"):
    st.subheader("Важливість ознак", icon=":material/format_list_numbered:")
    imp = load_feature_importance().head(12)
    imp["label"] = imp["feature"].map(FEATURE_LABELS).fillna(imp["feature"])
    chart = alt.Chart(imp).mark_bar(cornerRadiusEnd=5).encode(
        y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("importance:Q", title="Важливість (Random Forest)", axis=alt.Axis(format="%")),
        color=alt.Color("importance:Q", legend=None, scale=alt.Scale(scheme="tealblues")),
        tooltip=["label:N", alt.Tooltip("importance:Q", format=".1%")],
    )
    st.altair_chart(chart.properties(height=380), alt="Топ-12 найважливіших ознак")
    st.caption("Дохід району та нові локаційні ознаки (відстані до мегаполісів) — головні драйвери ціни.")

with c4, st.container(border=True, height="stretch"):
    st.subheader("Точність за ціновим сегментом", icon=":material/segment:")
    seg_labels = ["< $100k", "$100–200k", "$200–300k", "$300–400k", "> $400k"]
    by_seg = (
        p.assign(segment=pd.cut(p["actual"], [0, 100_000, 200_000, 300_000, 400_000, np.inf], labels=seg_labels),
                 ape=ape)
        .groupby("segment", observed=True, as_index=False)
        .agg(median_ape=("ape", "median"), n=("ape", "size"))
    )
    chart = alt.Chart(by_seg).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("segment:N", sort=seg_labels, title="Фактична ціна"),
        y=alt.Y("median_ape:Q", title="Медіанна похибка, %"),
        color=alt.Color("median_ape:Q", legend=None, scale=alt.Scale(scheme="orangered")),
        tooltip=[alt.Tooltip("segment:N", title="Сегмент"), alt.Tooltip("median_ape:Q", format=".1f", title="Похибка, %"),
                 alt.Tooltip("n:Q", title="Кварталів")],
    )
    rule = alt.Chart(pd.DataFrame({"y": [7]})).mark_rule(color="#0F766E", strokeDash=[6, 4], strokeWidth=2).encode(y="y:Q")
    st.altair_chart((chart + rule).properties(height=380), alt="Медіанна похибка за ціновими сегментами")
    st.caption("Пунктир — цільові 7% з технічного завдання. Найважче моделі даються найдешевші квартали.")

with st.container(border=True):
    st.subheader("Усі метрики", icon=":material/table:")
    st.dataframe(
        metrics.assign(model=metrics["model"].map(MODEL_LABELS)),
        hide_index=True,
        column_config={
            "model": "Модель",
            "RMSE": st.column_config.NumberColumn("RMSE", format="%.4f"),
            "MAE": st.column_config.NumberColumn("MAE", format="%.4f"),
            "R2": st.column_config.ProgressColumn("R²", format="%.3f", min_value=0, max_value=1),
            "MAPE_%": st.column_config.NumberColumn("MAPE", format="%.2f%%"),
            "MedianAPE_%": st.column_config.NumberColumn("Медіанна похибка", format="%.2f%%"),
            "within_7%_share": st.column_config.ProgressColumn("У межах ±7%", format="percent", min_value=0, max_value=1),
        },
        alt="Таблиця метрик усіх моделей",
    )
    st.caption("RMSE і MAE — у сотнях тисяч доларів (одиниці цільової змінної).")
