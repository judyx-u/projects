import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import LABELS, MODEL_LABELS, load_report

metrics = load_report("metrics.csv")
preds = load_report("test_predictions.csv")
best = metrics.loc[metrics["ROC_AUC"].idxmax()]
best_name = best["model"]

st.title("Якість моделі", icon=":material/insights:")
st.caption(
    f"Оцінка на відкладеній тестовій вибірці ({len(preds):,} клієнтів, 20% даних, стратифіковано). ".replace(",", " ")
    + f"Найкраща модель — **{MODEL_LABELS[best_name]}**."
)

with st.container(horizontal=True):
    st.metric("ROC-AUC", f"{best['ROC_AUC']:.3f}", icon=":material/target:", border=True,
              help="Здатність ранжувати: 0.5 — випадково, 1.0 — ідеально")
    st.metric("PR-AUC", f"{best['PR_AUC']:.3f}", icon=":material/area_chart:", border=True,
              help="Якість на рідкісному класі; базовий рівень дорівнює частці відтоку (0.27)")
    st.metric("Recall", f"{best['Recall_best']:.0%}", icon=":material/radar:", border=True,
              help=f"Частка знайдених клієнтів, що пішли, при порозі {best['best_threshold']:.2f}")
    st.metric("F1", f"{best['F1_best']:.3f}", icon=":material/balance:", border=True,
              help=f"Баланс точності й повноти при порозі {best['best_threshold']:.2f}")
    st.metric("Brier", f"{best['Brier']:.3f}", icon=":material/tune:", border=True,
              help="Якість імовірностей: менше — краще")

with st.container(border=True):
    st.subheader("Порівняння алгоритмів", icon=":material/leaderboard:")
    opts = {"ROC-AUC": "ROC_AUC", "PR-AUC": "PR_AUC", "F1 (оптимальний поріг)": "F1_best",
            "Recall (оптимальний поріг)": "Recall_best", "ROC-AUC на крос-валідації": "cv_ROC_AUC"}
    choice = st.segmented_control("Метрика", list(opts), default="ROC-AUC", key="churn_metric") or "ROC-AUC"
    col = opts[choice]
    cmp = metrics.dropna(subset=[col]).assign(name=lambda d: d["model"].map(MODEL_LABELS), is_best=lambda d: d["model"] == best_name)
    lo = float(cmp[col].min())
    bars = alt.Chart(cmp).mark_bar(cornerRadiusEnd=6, height=30).encode(
        y=alt.Y("name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(f"{col}:Q", title=choice, scale=alt.Scale(domain=[max(0, lo - 0.05), min(1, float(cmp[col].max()) + 0.01)])),
        color=alt.condition("datum.is_best", alt.value("#6D28D9"), alt.value("#94A3B8")),
        tooltip=["name:N", alt.Tooltip(f"{col}:Q", format=".4f")],
    )
    text = bars.mark_text(align="left", dx=6, fontWeight="bold").encode(text=alt.Text(f"{col}:Q", format=".3f"), color=alt.value("#64748B"))
    st.altair_chart((bars + text).properties(height=230), alt="Порівняння моделей за обраною метрикою")
    st.caption("Фіолетовим виділено модель, яка працює в API. Моделі дуже близькі: дані невеликі й добре "
               "описуються навіть логістичною регресією; ансамбль дає невеликий, але стабільний виграш.")

model_colors = alt.Color("name:N", title=None, legend=alt.Legend(orient="bottom", columns=3))
c1, c2 = st.columns(2, gap="medium")
with c1, st.container(border=True, height="stretch"):
    st.subheader("ROC-криві", icon=":material/show_chart:")
    roc = load_report("roc_curve.csv").assign(name=lambda d: d["model"].map(MODEL_LABELS))
    lines = alt.Chart(roc).mark_line(strokeWidth=2.5).encode(
        x=alt.X("fpr:Q", title="Хибні тривоги (FPR)", axis=alt.Axis(format="%")),
        y=alt.Y("tpr:Q", title="Знайдений відтік (TPR)", axis=alt.Axis(format="%")),
        color=model_colors,
    )
    diag = alt.Chart(pd.DataFrame({"v": [0, 1]})).mark_line(strokeDash=[6, 4], color="#94A3B8").encode(x="v:Q", y="v:Q")
    st.altair_chart(diag + lines, alt="ROC-криві всіх моделей")

with c2, st.container(border=True, height="stretch"):
    st.subheader("Precision–Recall", icon=":material/stacked_line_chart:")
    pr = load_report("pr_curve.csv").assign(name=lambda d: d["model"].map(MODEL_LABELS))
    lines = alt.Chart(pr).mark_line(strokeWidth=2.5).encode(
        x=alt.X("recall:Q", title="Повнота (Recall)", axis=alt.Axis(format="%")),
        y=alt.Y("precision:Q", title="Точність (Precision)", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.2, 1])),
        color=model_colors,
    )
    st.altair_chart(lines, alt="Криві точності та повноти всіх моделей")

# --- Поріг і матриця помилок ---------------------------------------------------
with st.container(border=True):
    st.subheader("Поріг класифікації", icon=":material/tune:")
    st.caption("Нижчий поріг — знаходимо більше клієнтів, що підуть, але частіше турбуємо лояльних.")
    thr = st.slider("Поріг імовірності", 0.05, 0.95, float(round(best["best_threshold"], 2)), 0.01, key="churn_thr")
    actual, proba = preds["actual"].to_numpy(), preds[best_name].to_numpy()
    pred = proba >= thr
    tp, fp = int((pred & (actual == 1)).sum()), int((pred & (actual == 0)).sum())
    fn, tn = int((~pred & (actual == 1)).sum()), int((~pred & (actual == 0)).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)

    left, right = st.columns([2, 3], gap="large")
    with left:
        cm = pd.DataFrame({
            "actual": ["Пішов", "Пішов", "Залишився", "Залишився"],
            "predicted": ["Прогноз: піде", "Прогноз: залишиться"] * 2,
            "n": [tp, fn, fp, tn], "ok": [True, False, False, True],
        })
        base = alt.Chart(cm).encode(
            x=alt.X("predicted:N", title=None, sort=["Прогноз: піде", "Прогноз: залишиться"], axis=alt.Axis(labelAngle=0, orient="top")),
            y=alt.Y("actual:N", title=None, sort=["Пішов", "Залишився"]),
        )
        rect = base.mark_rect(cornerRadius=8).encode(
            color=alt.condition("datum.ok", alt.value("#6D28D9"), alt.value("#F59E0B")),
            opacity=alt.Opacity("n:Q", legend=None, scale=alt.Scale(domain=[0, max(tn, 1)], range=[0.35, 1])),
            tooltip=[alt.Tooltip("actual:N", title="Факт"), alt.Tooltip("predicted:N", title="Прогноз"), alt.Tooltip("n:Q", title="Клієнтів")],
        )
        label = base.mark_text(fontSize=22, fontWeight="bold", color="white").encode(text="n:Q")
        st.altair_chart((rect + label).properties(height=240), alt="Матриця помилок за обраного порогу")
    with right:
        with st.container(horizontal=True):
            st.metric("Precision", f"{precision:.0%}", border=True, help="З тих, кого модель позначила, стільки реально пішли")
            st.metric("Recall", f"{recall:.0%}", border=True, help="Стільки клієнтів, що пішли, модель знайшла")
            st.metric("F1", f"{2 * precision * recall / max(precision + recall, 1e-9):.3f}", border=True)
        grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
        rows = []
        for t in grid:
            pr_ = proba >= t
            tp_ = (pr_ & (actual == 1)).sum()
            rows += [{"thr": t, "metric": "Precision", "value": tp_ / max(pr_.sum(), 1)},
                     {"thr": t, "metric": "Recall", "value": tp_ / max((actual == 1).sum(), 1)}]
        tradeoff = alt.Chart(pd.DataFrame(rows)).mark_line(strokeWidth=2.5).encode(
            x=alt.X("thr:Q", title="Поріг"), y=alt.Y("value:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("metric:N", title=None, legend=alt.Legend(orient="bottom")),
        )
        rule = alt.Chart(pd.DataFrame({"thr": [thr]})).mark_rule(strokeDash=[6, 4], color="#64748B").encode(x="thr:Q")
        st.altair_chart((tradeoff + rule).properties(height=180), alt="Точність і повнота залежно від порогу")

c3, c4 = st.columns(2, gap="medium")
with c3, st.container(border=True, height="stretch"):
    st.subheader("Важливість факторів", icon=":material/format_list_numbered:")
    imp = load_report("feature_importance.csv").head(12)
    imp["label"] = imp["feature"].map(LABELS).fillna(imp["feature"])
    chart = alt.Chart(imp).mark_bar(cornerRadiusEnd=5).encode(
        y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("importance:Q", title="Середній |SHAP|"),
        color=alt.Color("importance:Q", legend=None, scale=alt.Scale(scheme="purples")),
        tooltip=["label:N", alt.Tooltip("importance:Q", format=".3f")],
    )
    st.altair_chart(chart.properties(height=380), alt="Топ-12 найважливіших факторів відтоку")
    st.caption("Тип контракту, стаж і тип інтернету — головні драйвери відтоку.")

with c4, st.container(border=True, height="stretch"):
    st.subheader("Калібрування ймовірностей", icon=":material/straighten:")
    cal = load_report("calibration.csv")
    pts = alt.Chart(cal).mark_line(point=alt.OverlayMarkDef(size=90, filled=True), strokeWidth=2.5).encode(
        x=alt.X("predicted:Q", title="Прогнозована ймовірність", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("actual:Q", title="Фактична частка відтоку", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("predicted:Q", format=".0%", title="Прогноз"), alt.Tooltip("actual:Q", format=".0%", title="Факт")],
    )
    diag = alt.Chart(pd.DataFrame({"v": [0, 1]})).mark_line(strokeDash=[6, 4], color="#94A3B8").encode(x="v:Q", y="v:Q")
    st.altair_chart((diag + pts).properties(height=380), alt="Крива калібрування найкращої моделі")
    st.caption("Точки біля пунктиру означають, що ймовірностям можна довіряти: серед клієнтів "
               "з оцінкою 70% справді йде близько 70%.")

with st.container(border=True):
    st.subheader("Усі метрики", icon=":material/table:")
    st.dataframe(
        metrics.assign(model=metrics["model"].map(MODEL_LABELS)),
        hide_index=True,
        column_order=["model", "ROC_AUC", "cv_ROC_AUC", "PR_AUC", "Precision", "Recall", "F1", "best_threshold", "F1_best", "Recall_best", "Brier"],
        column_config={
            "model": "Модель",
            "ROC_AUC": st.column_config.ProgressColumn("ROC-AUC", format="%.3f", min_value=0.5, max_value=1),
            "cv_ROC_AUC": st.column_config.NumberColumn("ROC-AUC (CV)", format="%.3f"),
            "PR_AUC": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
            "Precision": st.column_config.NumberColumn("Precision @0.5", format="%.3f"),
            "Recall": st.column_config.NumberColumn("Recall @0.5", format="%.3f"),
            "F1": st.column_config.NumberColumn("F1 @0.5", format="%.3f"),
            "best_threshold": st.column_config.NumberColumn("Опт. поріг", format="%.2f"),
            "F1_best": st.column_config.NumberColumn("F1 (опт.)", format="%.3f"),
            "Recall_best": st.column_config.NumberColumn("Recall (опт.)", format="%.3f"),
            "Brier": st.column_config.NumberColumn("Brier", format="%.3f"),
        },
        alt="Таблиця метрик усіх моделей",
    )
