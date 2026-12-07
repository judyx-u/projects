import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import LEVELS, MODEL_LABELS, WEEKDAYS, label, load_report, series_names

metrics = load_report("metrics.csv")
val = load_report("validation.csv")
overall = metrics[metrics["level"] == "all"].set_index("model")
best_name = overall.drop(index="naive")["RMSLE"].idxmin()
best, naive = overall.loc[best_name], overall.loc["naive"]
MODELS = list(MODEL_LABELS)
model_scale = alt.Scale(domain=[MODEL_LABELS[m] for m in MODELS], range=["#94A3B8", "#10B981", "#1D4ED8", "#F59E0B"])

FEATURE_LABELS = {
    "series_code": "Який це ряд", "level_code": "Рівень ряду", "dow": "День тижня", "dom": "День місяця",
    "month": "Місяць", "promo": "Товарів на акції", "promo_dev": "Акції відносно звичного рівня",
    "holiday": "Свято", "closed": "Магазини зачинені", "payday": "День зарплати", "oil": "Ціна нафти",
    "lag_16": "Продажі 16 днів тому", "lag_21": "Продажі 21 день тому", "lag_28": "Продажі 28 днів тому",
    "roll_mean_7": "Середнє за тиждень", "roll_mean_28": "Середнє за 4 тижні", "roll_std_28": "Мінливість за 4 тижні",
    "prophet": "Прогноз Prophet", "resid_mean_7": "Помилка Prophet за тиждень", "resid_mean_28": "Помилка Prophet за 4 тижні",
}

st.title("Якість моделі", icon=":material/insights:")
st.caption(
    f"Ковзна валідація: {val['fold'].nunique()} вікна по 16 днів, {val[['level', 'name']].drop_duplicates().shape[0]} рядів. "
    f"Найкраща модель — **{MODEL_LABELS[best_name]}**."
)

with st.container(horizontal=True):
    st.metric("WAPE", f"{best['WAPE_%']:.1f}%", icon=":material/percent:", border=True,
              help="Сума абсолютних помилок, поділена на суму фактичних продажів")
    st.metric("RMSLE", f"{best['RMSLE']:.3f}", icon=":material/functions:", border=True,
              help="Метрика змагання Kaggle Store Sales: помилка в логарифмічній шкалі")
    st.metric("MAE", f"{best['MAE']:,.0f} од.".replace(",", " "), icon=":material/straighten:", border=True)
    st.metric("Виграш проти наївного", f"{1 - best['WAPE_%'] / naive['WAPE_%']:.0%}", icon=":material/trending_up:", border=True,
              help="Наскільки помилка менша, ніж у прогнозу «як минулого тижня»")
    st.metric("Точність", f"{100 - best['WAPE_%']:.1f}%", icon=":material/verified:", border=True, help="100% − WAPE")

with st.container(border=True):
    st.subheader("Порівняння підходів", icon=":material/leaderboard:")
    a, b = st.columns(2)
    metric = a.segmented_control("Метрика", ["WAPE_%", "RMSLE", "MAE"], default="WAPE_%", key="dm_metric",
                                 format_func=lambda m: m.replace("_%", ", %")) or "WAPE_%"
    lvl = b.segmented_control("Рівень", ["all", "total", "family", "store"], default="all", key="dm_level",
                              format_func=lambda v: {"all": "Усі ряди", **LEVELS}[v]) or "all"
    cmp = metrics[metrics["level"] == lvl].assign(name=lambda d: d["model"].map(MODEL_LABELS), is_best=lambda d: d["model"] == best_name)
    bars = alt.Chart(cmp).mark_bar(cornerRadiusEnd=6, height=32).encode(
        y=alt.Y("name:N", sort="x", title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X(f"{metric}:Q", title=metric.replace("_%", ", %")),
        color=alt.condition("datum.is_best", alt.value("#1D4ED8"), alt.value("#94A3B8")),
        tooltip=["name:N", alt.Tooltip(f"{metric}:Q", format=".3f")],
    )
    text = bars.mark_text(align="left", dx=6, fontWeight="bold").encode(
        text=alt.Text(f"{metric}:Q", format=".2f" if metric != "MAE" else ",.0f"), color=alt.value("#64748B"))
    st.altair_chart((bars + text).properties(height=210), alt="Порівняння моделей за обраною метрикою")
    st.caption("Менше — краще. Prophet сам поступається навіть наївному прогнозу: продажі мають різкі зсуви рівня, "
               "які він згладжує. LightGBM з лаговими ознаками ловить поточний рівень найкраще; гібрид виправляє "
               "Prophet, але чисте дерево на цих даних точніше.")

# --- Факт проти прогнозу -----------------------------------------------------------
with st.container(border=True):
    st.subheader("Факт проти прогнозу на валідації", icon=":material/show_chart:")
    a, b, c = st.columns([2, 3, 3])
    lv = a.segmented_control("Рівень", list(LEVELS), default="total", format_func=LEVELS.get, key="dm_val_level") or "total"
    nm = "Уся мережа" if lv == "total" else b.selectbox(LEVELS[lv], series_names(lv), format_func=label, key=f"dm_val_{lv}")
    shown = c.pills("Моделі", MODELS, selection_mode="multi", default=[best_name, "prophet"], format_func=MODEL_LABELS.get,
                    key="dm_models") or [best_name]
    one = val[(val["level"] == lv) & (val["name"] == nm)]
    long = one.melt(id_vars=["date", "fold"], value_vars=shown, var_name="model", value_name="pred")
    long["name"] = long["model"].map(MODEL_LABELS)
    actual = alt.Chart(one).mark_line(strokeWidth=3, color="#0B1530" if st.context.theme.type != "dark" else "#E6ECF8").encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(format="%d.%m")),
        y=alt.Y("actual:Q", title="Продажі, од.", axis=alt.Axis(format="~s"), scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("date:T", title="Дата", format="%d.%m.%Y"), alt.Tooltip("actual:Q", title="Факт", format=",.0f")],
    )
    lines = alt.Chart(long).mark_line(strokeWidth=2, strokeDash=[5, 3]).encode(
        x="date:T", y="pred:Q", detail="fold:N",
        color=alt.Color("name:N", title=None, scale=model_scale, legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("date:T", title="Дата", format="%d.%m.%Y"), "name:N", alt.Tooltip("pred:Q", title="Прогноз", format=",.0f")],
    )
    st.altair_chart((actual + lines).properties(height=340), alt="Фактичні продажі та прогнози моделей на валідаційних вікнах")
    err = (one[best_name] - one["actual"]).abs().sum() / max(one["actual"].sum(), 1)
    st.caption(f"Суцільна лінія — факт, пунктир — прогнози (кожне 16-денне вікно прогнозувалось окремо). "
               f"WAPE найкращої моделі для цього ряду: **{err:.1%}**.")

c1, c2 = st.columns(2, gap="medium")
with c1, st.container(border=True, height="stretch"):
    st.subheader("Помилка за горизонтом", icon=":material/timeline:")
    first = val.groupby("fold")["date"].transform("min")
    h = val.assign(step=(val["date"] - first).dt.days + 1)
    rows = []
    for m in MODELS:
        g = h.assign(e=(h[m] - h["actual"]).abs()).groupby("step").agg(e=("e", "sum"), a=("actual", "sum"))
        rows.append(pd.DataFrame({"step": g.index, "wape": g["e"] / g["a"], "name": MODEL_LABELS[m]}))
    chart = alt.Chart(pd.concat(rows)).mark_line(strokeWidth=2.5, point=True).encode(
        x=alt.X("step:O", title="День прогнозу", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("wape:Q", title="WAPE", axis=alt.Axis(format="%")),
        color=alt.Color("name:N", title=None, scale=model_scale, legend=alt.Legend(orient="bottom", columns=2)),
        tooltip=["name:N", alt.Tooltip("step:O", title="День"), alt.Tooltip("wape:Q", format=".1%")],
    )
    st.altair_chart(chart.properties(height=340), alt="WAPE моделей залежно від дня горизонту прогнозу")
    st.caption("Усі лаги в моделі не коротші за 16 днів, тому точність майже не падає до кінця горизонту.")

with c2, st.container(border=True, height="stretch"):
    st.subheader("Точність за категоріями", icon=":material/category:")
    f = val[val["level"] == "family"].assign(e=lambda d: (d[best_name] - d["actual"]).abs())
    by = f.groupby("name").agg(e=("e", "sum"), a=("actual", "sum")).reset_index()
    by = by[by["a"] > 0].assign(wape=lambda d: d["e"] / d["a"], label=lambda d: d["name"].map(label))
    by = by.sort_values("a", ascending=False).head(14)
    chart = alt.Chart(by).mark_bar(cornerRadiusEnd=5).encode(
        y=alt.Y("label:N", sort="x", title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("wape:Q", title="WAPE", axis=alt.Axis(format="%")),
        color=alt.Color("wape:Q", legend=None, scale=alt.Scale(scheme="orangered")),
        tooltip=[alt.Tooltip("label:N", title="Категорія"), alt.Tooltip("wape:Q", format=".1%"),
                 alt.Tooltip("a:Q", title="Продажі на валідації", format=",.0f")],
    )
    st.altair_chart(chart.properties(height=340), alt="WAPE найкращої моделі за 14 найбільшими категоріями")
    st.caption("14 найбільших категорій. Стабільні повсякденні товари прогнозуються найточніше.")

c3, c4 = st.columns(2, gap="medium")
with c3, st.container(border=True, height="stretch"):
    st.subheader("Важливість ознак", icon=":material/format_list_numbered:")
    imp = load_report("feature_importance.csv").head(12)
    imp["label"] = imp["feature"].map(FEATURE_LABELS).fillna(imp["feature"])
    chart = alt.Chart(imp).mark_bar(cornerRadiusEnd=5).encode(
        y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("importance:Q", title="Частка розбиттів у деревах", axis=alt.Axis(format="%")),
        color=alt.Color("importance:Q", legend=None, scale=alt.Scale(scheme="blues")),
        tooltip=["label:N", alt.Tooltip("importance:Q", format=".1%")],
    )
    st.altair_chart(chart.properties(height=380), alt="Топ-12 ознак моделі LightGBM")

with c4, st.container(border=True, height="stretch"):
    st.subheader("Сезонність за Prophet", icon=":material/waves:")
    comp = load_report("components.csv")
    comp = comp[comp["level"] == "total"]
    kind = st.segmented_control("Компонента", ["Тиждень", "Рік", "Тренд"], default="Тиждень", key="dm_comp") or "Тиждень"
    if kind == "Тиждень":
        w = comp.assign(dow=comp["date"].dt.dayofweek).groupby("dow", as_index=False)["weekly"].mean()
        w["day"], w["effect"] = w["dow"].map(lambda d: WEEKDAYS[d]), np.expm1(w["weekly"])
        chart = alt.Chart(w).mark_bar(cornerRadius=5).encode(
            x=alt.X("day:N", sort=WEEKDAYS, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("effect:Q", title="Вплив на продажі", axis=alt.Axis(format="+%")),
            color=alt.condition("datum.effect > 0", alt.value("#1D4ED8"), alt.value("#94A3B8")),
            tooltip=[alt.Tooltip("day:N", title="День"), alt.Tooltip("effect:Q", format="+.1%")],
        )
    elif kind == "Рік":
        y = comp.assign(doy=comp["date"].dt.dayofyear).groupby("doy", as_index=False)["yearly"].mean()
        y["effect"], y["date"] = np.expm1(y["yearly"]), pd.Timestamp("2016-01-01") + pd.to_timedelta(y["doy"] - 1, unit="D")
        chart = alt.Chart(y).mark_area(line={"strokeWidth": 2.5}, opacity=0.2).encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%b")),
            y=alt.Y("effect:Q", title="Вплив на продажі", axis=alt.Axis(format="+%")),
            tooltip=[alt.Tooltip("date:T", format="%d %b"), alt.Tooltip("effect:Q", format="+.1%")],
        )
    else:
        t = comp.assign(level_=np.expm1(comp["trend"]))
        chart = alt.Chart(t).mark_line(strokeWidth=3).encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("level_:Q", title="Базовий рівень продажів, од.", axis=alt.Axis(format="~s"), scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("date:T", format="%d.%m.%Y"), alt.Tooltip("level_:Q", format=",.0f")],
        )
    st.altair_chart(chart.properties(height=320), alt=f"Компонента Prophet: {kind}")
    st.caption("Розклад ряду всієї мережі. Prophet слабший у прогнозі, зате пояснює структуру попиту.")

with st.container(border=True):
    st.subheader("Усі метрики", icon=":material/table:")
    st.dataframe(
        metrics.assign(model=metrics["model"].map(MODEL_LABELS), level=metrics["level"].map({"all": "Усі ряди", **LEVELS})),
        hide_index=True,
        column_config={
            "model": "Модель", "level": "Рівень",
            "RMSLE": st.column_config.NumberColumn("RMSLE", format="%.4f"),
            "MAE": st.column_config.NumberColumn("MAE, од.", format="%d"),
            "WAPE_%": st.column_config.ProgressColumn("WAPE", format="%.1f%%", min_value=0, max_value=float(metrics["WAPE_%"].max())),
        },
        alt="Таблиця метрик усіх моделей за рівнями",
    )
