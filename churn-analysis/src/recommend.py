"""Рекомендації з утримання клієнтів (розвиток правил із Лістингу 7 програми)."""

HIGH_RISK = 0.7
MEDIUM_RISK = 0.4

# (ключ, пов'язані поля, умова, текст рекомендації)
RULES = [
    ("contract", ["Contract"], lambda c, q: c["Contract"] == "Month-to-month",
     "Запропонувати річний контракт зі знижкою"),
    ("support", ["TechSupport", "n_protection"], lambda c, q: c["TechSupport"] == "No",
     "Надати безкоштовну технічну підтримку на 3 місяці"),
    ("price", ["MonthlyCharges", "charge_delta", "avg_charge"], lambda c, q: float(c["MonthlyCharges"]) > q,
     "Переглянути тариф: персональна знижка або дешевший пакет"),
    ("payment", ["PaymentMethod", "auto_pay"], lambda c, q: c["PaymentMethod"] == "Electronic check",
     "Перевести на автоплатіж із бонусом за підключення"),
    ("security", ["OnlineSecurity", "n_protection"], lambda c, q: c["OnlineSecurity"] == "No",
     "Додати пакет онлайн-захисту безкоштовно на пробний період"),
    ("onboarding", ["tenure", "is_new", "TotalCharges"], lambda c, q: float(c["tenure"]) <= 6,
     "Програма адаптації нового клієнта: дзвінок персонального менеджера"),
    ("fiber", ["InternetService"], lambda c, q: c["InternetService"] == "Fiber optic",
     "Перевірити якість оптоволоконного з'єднання та запропонувати діагностику"),
]


def risk_level(probability: float) -> str:
    if probability > HIGH_RISK:
        return "high"
    return "medium" if probability > MEDIUM_RISK else "low"


def recommend(customer: dict, contributions: dict | None = None, price_q75: float = 89.85, top: int = 4) -> list:
    """Рекомендації, впорядковані за тим, наскільки відповідний фактор підвищує ризик саме цього клієнта."""
    matched = []
    for order, (key, fields, condition, text) in enumerate(RULES):
        if not condition(customer, price_q75):
            continue
        impact = sum((contributions or {}).get(f, 0.0) for f in fields)
        matched.append((impact, -order, key, text))
    matched.sort(reverse=True)
    return [{"key": key, "text": text, "impact": round(float(impact), 3)} for impact, _, key, text in matched[:top]]
