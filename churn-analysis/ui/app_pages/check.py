import altair as alt
import pandas as pd
import requests
import streamlit as st

from common import CATEGORIES, LABELS, RISK_LABELS, api_predict, api_predict_batch, money, tr

PRESETS = {
    "Під загрозою": dict(
        gender="Female", SeniorCitizen=0, Partner="No", Dependents="No", tenure=3, PhoneService="Yes",
        MultipleLines="No", InternetService="Fiber optic", OnlineSecurity="No", OnlineBackup="No",
        DeviceProtection="No", TechSupport="No", StreamingTV="Yes", StreamingMovies="Yes",
        Contract="Month-to-month", PaperlessBilling="Yes", PaymentMethod="Electronic check", MonthlyCharges=94.0),
    "Сумнівається": dict(
        gender="Male", SeniorCitizen=0, Partner="Yes", Dependents="No", tenure=18, PhoneService="Yes",
        MultipleLines="Yes", InternetService="Fiber optic", OnlineSecurity="No", OnlineBackup="Yes",
        DeviceProtection="No", TechSupport="No", StreamingTV="No", StreamingMovies="Yes",
        Contract="Month-to-month", PaperlessBilling="Yes", PaymentMethod="Credit card (automatic)", MonthlyCharges=89.0),
    "Лояльний": dict(
        gender="Male", SeniorCitizen=0, Partner="Yes", Dependents="Yes", tenure=60, PhoneService="Yes",
        MultipleLines="Yes", InternetService="DSL", OnlineSecurity="Yes", OnlineBackup="Yes",
        DeviceProtection="Yes", TechSupport="Yes", StreamingTV="No", StreamingMovies="No",
        Contract="Two year", PaperlessBilling="No", PaymentMethod="Bank transfer (automatic)", MonthlyCharges=65.0),
}
# Як кожен захід змінює профіль клієнта (для оцінки ефекту "що, якщо")
ACTIONS = {
    "contract": lambda c: {**c, "Contract": "One year"},
    "support": lambda c: {**c, "TechSupport": "Yes"},
    "price": lambda c: {**c, "MonthlyCharges": round(c["MonthlyCharges"] * 0.85, 2)},
    "payment": lambda c: {**c, "PaymentMethod": "Credit card (automatic)"},
    "security": lambda c: {**c, "OnlineSecurity": "Yes"},
}
INTERNET_FIELDS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
RISK_BADGE = {"high": "red", "medium": "orange", "low": "green"}

if "c_tenure" not in st.session_state:
    for k, v in PRESETS["Під загрозою"].items():
        st.session_state[f"c_{k}"] = v
st.session_state.setdefault("check_result", None)


def apply_preset():
    name = st.session_state.check_preset
    if name:
        for k, v in PRESETS[name].items():
            st.session_state[f"c_{k}"] = v


def select(col, field, options=None):
    return col.selectbox(LABELS[field], options or CATEGORIES[field], key=f"c_{field}", format_func=tr)


st.title("Перевірка клієнта", icon=":material/person_search:")
st.caption("Введіть профіль клієнта — модель оцінить ризик відтоку, пояснить причини та запропонує заходи.")
st.pills("Готові профілі", list(PRESETS), key="check_preset", on_change=apply_preset)

form_col, out_col = st.columns([5, 7], gap="large")
with form_col, st.form("check_form", border=True):
    st.subheader("Клієнт", icon=":material/person:")
    a, b = st.columns(2)
    select(a, "gender")
    select(b, "SeniorCitizen")
    select(a, "Partner")
    select(b, "Dependents")
    st.slider(LABELS["tenure"], 0, 72, key="c_tenure")

    st.subheader("Послуги", icon=":material/router:")
    a, b = st.columns(2)
    select(a, "InternetService")
    select(b, "PhoneService")
    select(a, "MultipleLines", ["No", "Yes"])
    for i, field in enumerate(INTERNET_FIELDS):
        select(b if i % 2 == 0 else a, field, ["No", "Yes"])

    st.subheader("Договір і оплата", icon=":material/receipt_long:")
    a, b = st.columns(2)
    select(a, "Contract")
    select(b, "PaperlessBilling")
    select(a, "PaymentMethod")
    b.number_input(LABELS["MonthlyCharges"] + ", $", 18.0, 120.0, key="c_MonthlyCharges", step=1.0)
    submitted = st.form_submit_button("Оцінити ризик", type="primary", icon=":material/auto_awesome:", width="stretch")

if submitted:
    record = {f: st.session_state[f"c_{f}"] for f in PRESETS["Лояльний"]}
    record["SeniorCitizen"] = int(record["SeniorCitizen"])
    # Узгодження залежних полів: без інтернету чи телефону додаткових послуг немає
    if record["InternetService"] == "No":
        record.update({f: "No internet service" for f in INTERNET_FIELDS})
    if record["PhoneService"] == "No":
        record["MultipleLines"] = "No phone service"
    record["TotalCharges"] = round(record["MonthlyCharges"] * record["tenure"], 2)
    try:
        with st.spinner("Модель рахує…"):
            result = api_predict(record)
            variants = [(r, ACTIONS[r["key"]](record)) for r in result["recommendations"] if r["key"] in ACTIONS]
            effects = api_predict_batch([v for _, v in variants]) if variants else []
        st.session_state.check_result = {
            "record": record, **result,
            "effects": [{"text": r["text"], "after": e["churn_probability"]} for (r, _), e in zip(variants, effects)],
        }
    except (requests.RequestException, ValueError) as e:
        st.session_state.check_result = None
        form_col.error(f"Не вдалося отримати оцінку: {e}", icon=":material/error:")

res = st.session_state.check_result
with out_col:
    if res is None:
        st.info("Заповніть профіль і натисніть **Оцінити ризик**.", icon=":material/touch_app:")
    else:
        p = res["churn_probability"]
        with st.container(border=True):
            st.subheader("Оцінка ризику", icon=":material/speed:")
            st.badge(f"{RISK_LABELS[res['risk_level']]} ризик", color=RISK_BADGE[res["risk_level"]],
                     icon=":material/warning:" if res["risk_level"] == "high" else ":material/shield:")
            m1, m2, m3 = st.columns(3)
            m1.metric("Імовірність відтоку", f"{p:.0%}", height="stretch")
            m2.metric("Очікувані втрати за рік", money(res["expected_annual_loss"]), height="stretch")
            m3.metric("Річний платіж", money(res["record"]["MonthlyCharges"] * 12), height="stretch")
            st.progress(p, text="Шкала ризику: 0% — залишиться, 100% — піде")

        with st.container(border=True):
            st.subheader("Чому модель так вважає", icon=":material/psychology:")
            factors = pd.DataFrame(res["factors"])
            factors["label"] = [
                f"{LABELS.get(f, f)}: {tr(v)}" if v is not None else LABELS.get(f, f)
                for f, v in zip(factors["feature"], factors["value"])
            ]
            factors["direction"] = factors["impact"].map(lambda v: "Підвищує ризик" if v > 0 else "Знижує ризик")
            chart = alt.Chart(factors).mark_bar(cornerRadius=5, height=24).encode(
                y=alt.Y("label:N", sort=alt.EncodingSortField("impact", order="descending"), title=None,
                        axis=alt.Axis(labelLimit=320)),
                x=alt.X("impact:Q", title="Внесок у ризик (логарифм шансів)"),
                color=alt.Color("direction:N", title=None, legend=alt.Legend(orient="bottom"),
                                scale=alt.Scale(domain=["Підвищує ризик", "Знижує ризик"], range=["#E11D48", "#10B981"])),
                tooltip=[alt.Tooltip("label:N", title="Фактор"), alt.Tooltip("impact:Q", title="Внесок", format="+.2f")],
            )
            st.altair_chart(chart.properties(height=320), alt="Внески факторів у прогноз відтоку для цього клієнта")
            st.caption("Внески розраховано за SHAP-значеннями моделі LightGBM з ансамблю.")

        with st.container(border=True):
            st.subheader("Що зробити", icon=":material/tips_and_updates:")
            if not res["recommendations"]:
                st.success("Особливих заходів не потрібно — клієнт виглядає лояльним.", icon=":material/check_circle:")
            effect_by_text = {e["text"]: e["after"] for e in res["effects"]}
            for rec in res["recommendations"]:
                after = effect_by_text.get(rec["text"])
                row, delta = st.columns([4, 1], vertical_alignment="center")
                row.markdown(f":material/arrow_forward: {rec['text']}")
                if after is not None:
                    delta.badge(f"{(after - p) * 100:+.0f} п.п.", color="green" if after < p else "gray")
            if res["effects"]:
                st.caption("Праворуч — як змінилась би оцінка моделі, якби захід спрацював. "
                           "Це кореляція в даних, а не гарантований причинний ефект.")
