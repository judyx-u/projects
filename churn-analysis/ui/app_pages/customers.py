import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import HIGH_RISK, ID_COL, LABELS, RISK_ORDER, TARGET, VALUES, customers, money

df = customers()
active = (df[df[TARGET] == 0] if TARGET in df.columns else df).sort_values("churn_proba", ascending=False)

st.title("Група ризику", icon=":material/warning:")
st.caption("Активні клієнти, впорядковані за ймовірністю відтоку, з персональними заходами утримання.")

# --- Фільтри -----------------------------------------------------------------
with st.container(border=True):
    f1, f2, f3, f4 = st.columns([3, 3, 2, 2], gap="medium", vertical_alignment="bottom")
    risks = f1.pills("Рівень ризику", RISK_ORDER, selection_mode="multi", default=["Високий"], key="cust_risk")
    contracts = f2.pills("Контракт", list(VALUES[c] for c in ("Month-to-month", "One year", "Two year")),
                         selection_mode="multi", key="cust_contract")
    min_charge = f3.number_input("Платіж від, $", 0, 120, 0, step=10, key="cust_charge")
    search = f4.text_input("ID клієнта", placeholder="напр. 7590", key="cust_search")

view = active
if risks:
    view = view[view["risk_label"].isin(risks)]
if contracts:
    view = view[view["Contract"].map(VALUES).isin(contracts)]
view = view[view["MonthlyCharges"] >= min_charge]
if search:
    view = view[view[ID_COL].astype(str).str.contains(search.strip(), case=False, regex=False)]

with st.container(horizontal=True):
    st.metric("Клієнтів у вибірці", f"{len(view):,}".replace(",", " "), icon=":material/group:", border=True)
    st.metric("Середня ймовірність відтоку", f"{view['churn_proba'].mean():.0%}" if len(view) else "—",
              icon=":material/percent:", border=True)
    st.metric("Місячна виручка під ризиком", money(view["MonthlyCharges"].sum()), icon=":material/payments:", border=True)
    st.metric("Очікувані втрати за рік", money(view["expected_loss"].sum()), icon=":material/money_off:", border=True)

with st.container(border=True):
    head, action = st.columns([4, 1], vertical_alignment="center")
    head.subheader("Клієнти", icon=":material/table_view:")
    cols = [ID_COL, "churn_proba", "risk_label", "tenure", "Contract", "MonthlyCharges", "expected_loss", "recommendations"]
    table = view[cols].assign(Contract=view["Contract"].map(VALUES))
    with action, st.container(horizontal=True, horizontal_alignment="right"):
        st.download_button("CSV", table.to_csv(index=False).encode("utf-8-sig"), "risk_customers.csv", "text/csv",
                           icon=":material/download:")
    st.dataframe(
        table.head(1000), hide_index=True, height=420,
        column_config={
            ID_COL: "ID клієнта",
            "churn_proba": st.column_config.ProgressColumn("Імовірність відтоку", format="percent", min_value=0, max_value=1),
            "risk_label": "Ризик",
            "tenure": st.column_config.NumberColumn("Стаж", format="%d міс."),
            "Contract": "Контракт",
            "MonthlyCharges": st.column_config.NumberColumn("Платіж", format="$%.2f"),
            "expected_loss": st.column_config.NumberColumn("Очікувані втрати / рік", format="$%d"),
            "recommendations": st.column_config.TextColumn("Рекомендації", width="large"),
        },
        alt="Таблиця клієнтів групи ризику з рекомендаціями",
    )
    if len(table) > 1000:
        st.caption(f"Показано перші 1000 із {len(table)}. Повний список — у CSV.")

# --- Симулятор кампанії утримання -----------------------------------------------
with st.container(border=True):
    st.subheader("Симулятор кампанії утримання", icon=":material/calculate:")
    st.caption("Скільки клієнтів охопити пропозицією, щоб кампанія окупилась? "
               "Клієнти обираються від найризикованіших.")
    s1, s2, s3 = st.columns(3, gap="medium")
    share = s1.slider("Охопити найризикованіших, % бази", 1, 100, 15, key="sim_share")
    cost = s2.slider("Вартість пропозиції на клієнта, $", 10, 300, 60, step=10, key="sim_cost")
    success = s3.slider("Успішність утримання, %", 5, 80, 30, step=5, key="sim_success",
                        help="Частка клієнтів, які збиралися піти, але залишаться після пропозиції")

    ranked = active.reset_index(drop=True)
    # Утримана виручка: клієнт, що пішов би (імовірність p), з імовірністю success лишається на рік
    saved = (ranked["expected_loss"] * success / 100).cumsum()
    spent = cost * (np.arange(len(ranked)) + 1)
    curve = pd.DataFrame({"share": (np.arange(len(ranked)) + 1) / len(ranked) * 100, "saved": saved, "spent": spent})
    curve["net"] = curve["saved"] - curve["spent"]
    n = max(1, int(round(len(ranked) * share / 100)))
    point = curve.iloc[n - 1]
    best = curve.loc[curve["net"].idxmax()]

    with st.container(horizontal=True):
        st.metric("Охоплено клієнтів", f"{n:,}".replace(",", " "), border=True)
        st.metric("Витрати", money(point["spent"]), border=True)
        st.metric("Утримана виручка", money(point["saved"]), border=True)
        st.metric("Чистий ефект", money(point["net"]), f"ROI {point['net'] / point['spent']:+.0%}", border=True)

    step = max(1, len(curve) // 300)
    line = alt.Chart(curve.iloc[::step]).mark_area(line={"strokeWidth": 3}, opacity=0.2).encode(
        x=alt.X("share:Q", title="Охоплення, % бази (від найризикованіших)"),
        y=alt.Y("net:Q", title="Чистий ефект, $", axis=alt.Axis(format="~s")),
        tooltip=[alt.Tooltip("share:Q", title="Охоплення, %", format=".0f"), alt.Tooltip("net:Q", title="Чистий ефект", format="$,.0f")],
    )
    marks = pd.DataFrame({"share": [point["share"], best["share"]], "net": [point["net"], best["net"]],
                          "what": ["Обране охоплення", "Оптимум"]})
    dots = alt.Chart(marks).mark_point(size=180, filled=True).encode(
        x="share:Q", y="net:Q",
        color=alt.Color("what:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=["Обране охоплення", "Оптимум"], range=["#E11D48", "#10B981"])),
    )
    st.altair_chart(line + dots, alt="Чистий ефект кампанії залежно від охоплення")
    st.caption(f"Оптимум за цих припущень: охопити **{best['share']:.0f}%** бази — чистий ефект **{money(best['net'])}**. "
               f"Поріг високого ризику ({HIGH_RISK:.0%}) відповідає {(active['churn_proba'] > HIGH_RISK).mean():.0%} бази.")
