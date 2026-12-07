import altair as alt
import pandas as pd
import streamlit as st

from common import HIGH_RISK, LABELS, MEDIUM_RISK, RISK_COLORS, RISK_ORDER, TARGET, VALUES, customers, money

df = customers()
has_actual = TARGET in df.columns
# Втратити можна лише тих, хто ще не пішов
active = df[df[TARGET] == 0] if has_actual else df
risk_scale = alt.Scale(domain=RISK_ORDER, range=[RISK_COLORS[r] for r in RISK_ORDER])

st.title("Аналіз відтоку клієнтів", icon=":material/group_remove:")
st.caption("Хто з клієнтів може піти, скільки це коштуватиме та що зробити, щоб їх утримати.")

# --- Ключові метрики -----------------------------------------------------------
high_risk = active[active["churn_proba"] > HIGH_RISK]
potential_loss = active["expected_loss"].sum()
with st.container(horizontal=True):
    if has_actual:
        st.metric("Рівень відтоку", f"{df[TARGET].mean():.1%}", icon=":material/trending_down:", border=True,
                  help="Частка клієнтів, які вже пішли")
    else:
        st.metric("Очікуваний відтік", f"{df['churn_proba'].mean():.1%}", icon=":material/trending_down:", border=True,
                  help="Середня прогнозована ймовірність відтоку")
    st.metric("Середній стаж", f"{df['tenure'].mean():.1f} міс.", icon=":material/schedule:", border=True)
    st.metric("Клієнтів високого ризику", f"{len(high_risk):,}".replace(",", " "), icon=":material/warning:",
              border=True, help=f"Активні клієнти з імовірністю відтоку понад {HIGH_RISK:.0%}")
    st.metric("Потенційні втрати за рік", money(potential_loss), icon=":material/payments:", border=True,
              help="Сума (імовірність відтоку × річний платіж) по активних клієнтах")
    st.metric("Частка виручки під ризиком", f"{potential_loss / (active['MonthlyCharges'].sum() * 12):.1%}",
              icon=":material/pie_chart:", border=True)

# --- Розподіл імовірностей + рівні ризику ---------------------------------------
c1, c2 = st.columns([3, 2], gap="medium")
with c1, st.container(border=True, height="stretch"):
    st.subheader("Розподіл імовірностей відтоку", icon=":material/equalizer:")
    st.caption("Активні клієнти. Пунктир — межі середнього та високого ризику.")
    hist = alt.Chart(active).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("churn_proba:Q", bin=alt.Bin(step=0.05), title="Імовірність відтоку", axis=alt.Axis(format="%")),
        y=alt.Y("count():Q", title="Клієнтів"),
        color=alt.Color("risk_label:N", title="Ризик", scale=risk_scale, legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("risk_label:N", title="Ризик"), alt.Tooltip("count():Q", title="Клієнтів")],
    )
    rules = alt.Chart(pd.DataFrame({"x": [MEDIUM_RISK, HIGH_RISK]})).mark_rule(strokeDash=[6, 4], color="#64748B").encode(x="x:Q")
    st.altair_chart(hist + rules, alt="Гістограма прогнозованих імовірностей відтоку за рівнями ризику")

with c2, st.container(border=True, height="stretch"):
    st.subheader("Рівні ризику", icon=":material/donut_large:")
    tiers = active.groupby("risk_label").agg(n=("churn_proba", "size"), loss=("expected_loss", "sum")).reset_index()
    donut = alt.Chart(tiers).mark_arc(innerRadius=70, cornerRadius=4, padAngle=0.02).encode(
        theta="n:Q",
        color=alt.Color("risk_label:N", title=None, scale=risk_scale, legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("risk_label:N", title="Ризик"), alt.Tooltip("n:Q", title="Клієнтів"),
                 alt.Tooltip("loss:Q", title="Очікувані втрати", format="$,.0f")],
    )
    st.altair_chart(donut.properties(height=260), alt="Кільцева діаграма клієнтів за рівнями ризику")
    top_share = tiers.loc[tiers["risk_label"] == "Високий", "loss"].sum() / max(potential_loss, 1)
    st.caption(f"Група високого ризику — **{len(high_risk) / max(len(active), 1):.0%}** клієнтів, "
               f"але **{top_share:.0%}** очікуваних втрат.")

# --- Відтік за сегментами ---------------------------------------------------------
rate_col = TARGET if has_actual else "churn_proba"
rate_title = "Рівень відтоку" if has_actual else "Середня ймовірність відтоку"

with st.container(border=True):
    st.subheader("Відтік за сегментами", icon=":material/segment:")
    dims = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "SeniorCitizen", "Partner"]
    dim = st.segmented_control("Ознака", dims, default="Contract", format_func=LABELS.get, key="dash_dim") or "Contract"
    seg = df.groupby(dim).agg(rate=(rate_col, "mean"), n=(rate_col, "size")).reset_index()
    seg["segment"] = seg[dim].map(lambda v: VALUES.get(v, v))
    overall = df[rate_col].mean()
    bars = alt.Chart(seg).mark_bar(cornerRadiusEnd=6, height=30).encode(
        y=alt.Y("segment:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
        x=alt.X("rate:Q", title=rate_title, axis=alt.Axis(format="%")),
        color=alt.Color("rate:Q", legend=None, scale=alt.Scale(scheme="orangered")),
        tooltip=[alt.Tooltip("segment:N", title=LABELS[dim]), alt.Tooltip("rate:Q", title=rate_title, format=".1%"),
                 alt.Tooltip("n:Q", title="Клієнтів")],
    )
    text = bars.mark_text(align="left", dx=6, fontWeight="bold").encode(text=alt.Text("rate:Q", format=".0%"), color=alt.value("#64748B"))
    avg = alt.Chart(pd.DataFrame({"x": [overall]})).mark_rule(strokeDash=[6, 4], color="#64748B").encode(x="x:Q")
    st.altair_chart((bars + text + avg).properties(height=max(120, 48 * len(seg))), alt=f"Рівень відтоку за ознакою {LABELS[dim]}")
    worst = seg.loc[seg["rate"].idxmax()]
    st.caption(f"Пунктир — середнє по базі ({overall:.1%}). Найризикованіший сегмент: "
               f"**{worst['segment']}** — {worst['rate']:.0%}.")

c3, c4 = st.columns(2, gap="medium")
with c3, st.container(border=True, height="stretch"):
    st.subheader("Відтік за стажем клієнта", icon=":material/timeline:")
    bins, labels = [-1, 6, 12, 24, 36, 48, 60, 100], ["0–6", "7–12", "13–24", "25–36", "37–48", "49–60", "61+"]
    by_tenure = (
        df.assign(bucket=pd.cut(df["tenure"], bins=bins, labels=labels))
        .groupby("bucket", observed=True).agg(rate=(rate_col, "mean"), n=(rate_col, "size")).reset_index()
    )
    chart = alt.Chart(by_tenure).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X("bucket:N", sort=labels, title="Стаж, місяців", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rate:Q", title=rate_title, axis=alt.Axis(format="%")),
        color=alt.Color("rate:Q", legend=None, scale=alt.Scale(scheme="orangered")),
        tooltip=[alt.Tooltip("bucket:N", title="Стаж"), alt.Tooltip("rate:Q", format=".1%", title=rate_title),
                 alt.Tooltip("n:Q", title="Клієнтів")],
    )
    st.altair_chart(chart, alt="Рівень відтоку залежно від стажу клієнта")
    st.caption("Найбільше клієнтів втрачається в перші пів року — критичний період адаптації.")

with c4, st.container(border=True, height="stretch"):
    st.subheader("Контракт × інтернет", icon=":material/grid_on:")
    heat = df.groupby(["Contract", "InternetService"]).agg(rate=(rate_col, "mean"), n=(rate_col, "size")).reset_index()
    heat["contract"] = heat["Contract"].map(VALUES)
    heat["internet"] = heat["InternetService"].map(lambda v: VALUES.get(v, v)).replace({"Ні": "Без інтернету"})
    base = alt.Chart(heat).encode(
        x=alt.X("internet:N", title="Інтернет", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("contract:N", title="Контракт", sort=["Помісячний", "На рік", "На два роки"]),
    )
    rect = base.mark_rect(cornerRadius=6).encode(
        color=alt.Color("rate:Q", legend=None, scale=alt.Scale(scheme="orangered")),
        tooltip=[alt.Tooltip("contract:N", title="Контракт"), alt.Tooltip("internet:N", title="Інтернет"),
                 alt.Tooltip("rate:Q", format=".1%", title=rate_title), alt.Tooltip("n:Q", title="Клієнтів")],
    )
    label = base.mark_text(fontWeight="bold", fontSize=14).encode(
        text=alt.Text("rate:Q", format=".0%"),
        color=alt.condition("datum.rate > 0.25", alt.value("white"), alt.value("#1A1033")),
    )
    st.altair_chart((rect + label).properties(height=260), alt="Теплова карта відтоку за типом контракту та інтернету")
    st.caption("Помісячний контракт з оптоволокном — найризикованіше поєднання.")

# --- Рекомендації з утримання -------------------------------------------------------
with st.container(border=True):
    st.subheader("Рекомендації з утримання", icon=":material/tips_and_updates:")
    if high_risk.empty:
        st.success("Клієнтів високого ризику немає.", icon=":material/check_circle:")
    else:
        st.markdown(f"**{len(high_risk)} клієнтів під високим ризиком.** Найчастіші заходи для цієї групи:")
        recs = (
            high_risk.assign(rec=high_risk["recommendations"].str.split(" | ", regex=False)).explode("rec")
            .query("rec != ''").groupby("rec").agg(n=("rec", "size"), loss=("expected_loss", "sum")).reset_index()
            .sort_values("n", ascending=False)
        )
        chart = alt.Chart(recs).mark_bar(cornerRadiusEnd=6, height=26).encode(
            y=alt.Y("rec:N", sort="-x", title=None, axis=alt.Axis(labelLimit=460)),
            x=alt.X("n:Q", title="Клієнтів високого ризику, яким підходить захід"),
            tooltip=[alt.Tooltip("rec:N", title="Захід"), alt.Tooltip("n:Q", title="Клієнтів"),
                     alt.Tooltip("loss:Q", title="Виручка під ризиком", format="$,.0f")],
        )
        st.altair_chart(chart.properties(height=max(120, 40 * len(recs))), alt="Найчастіші рекомендації для клієнтів високого ризику")
        st.caption("Повний список клієнтів із персональними рекомендаціями — на сторінці «Група ризику».")
