"""Flask API прогнозів попиту. Прогнози будує train.py; API підхоплює нові файли автоматично."""
import json
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request

ROOT = Path(__file__).parent
FORECASTS = ROOT / "reports" / "forecasts.csv"
SERIES = ROOT / "data" / "series.csv"
INFO = ROOT / "models" / "model_info.json"

app = Flask(__name__)
_cache = {"stamp": None}


def state() -> dict:
    """Перечитує артефакти, якщо train.py їх оновив (автоматичне оновлення прогнозів)."""
    stamp = (FORECASTS.stat().st_mtime, INFO.stat().st_mtime)
    if _cache["stamp"] != stamp:
        _cache.update(
            stamp=stamp,
            forecasts=pd.read_csv(FORECASTS, parse_dates=["date"]),
            history=pd.read_csv(SERIES, parse_dates=["date"]),
            info=json.loads(INFO.read_text(encoding="utf-8")),
        )
    return _cache


def records(df: pd.DataFrame, cols: list) -> list:
    out = df[cols].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out.round(2).to_dict(orient="records")


@app.get("/health")
def health():
    info = state()["info"]
    return jsonify({"status": "ok", "model": info["best_model"], "forecast_end": info["forecast_end"]})


@app.get("/model/info")
def model_info():
    return jsonify(state()["info"])


@app.get("/series")
def series():
    keys = state()["forecasts"][["level", "name"]].drop_duplicates()
    return jsonify({level: sorted(part["name"]) for level, part in keys.groupby("level")})


@app.get("/forecast")
def forecast():
    s = state()
    level = request.args.get("level", "total")
    name = request.args.get("name", "Уся мережа")
    scenario = request.args.get("scenario", "base")
    try:
        horizon = int(request.args.get("horizon", s["info"]["horizon_days"]))
        history_days = int(request.args.get("history_days", 90))
    except ValueError:
        return jsonify({"error": "horizon та history_days мають бути цілими числами"}), 400
    if not 1 <= horizon <= s["info"]["horizon_days"]:
        return jsonify({"error": f"horizon має бути від 1 до {s['info']['horizon_days']}"}), 400
    if scenario not in s["info"]["scenarios"]:
        return jsonify({"error": f"Невідомий сценарій. Доступні: {list(s['info']['scenarios'])}"}), 400

    fc = s["forecasts"]
    fc = fc[(fc["level"] == level) & (fc["name"] == name) & (fc["scenario"] == scenario)].sort_values("date").head(horizon)
    if fc.empty:
        return jsonify({"error": f"Ряд не знайдено: level={level}, name={name}. Перелік — GET /series"}), 404

    hist = s["history"]
    hist = hist[(hist["level"] == level) & (hist["name"] == name)].sort_values("date").tail(max(history_days, 0))
    previous = hist["sales"].tail(horizon).sum()
    total = fc["forecast"].sum()
    peak = fc.loc[fc["forecast"].idxmax()]
    return jsonify({
        "level": level, "name": name, "scenario": scenario, "horizon": horizon, "model": s["info"]["best_model"],
        "summary": {
            "total_forecast": round(float(total), 2),
            "previous_period": round(float(previous), 2),
            "change_pct": round(float((total / previous - 1) * 100), 2) if previous else None,
            # Запас із покриттям верхньої межі 80% інтервалу
            "recommended_stock": round(float(fc["upper"].sum()), 2),
            "peak_date": peak["date"].strftime("%Y-%m-%d"),
            "peak_value": round(float(peak["forecast"]), 2),
        },
        "forecast": records(fc, ["date", "forecast", "lower", "upper", "onpromotion"]),
        "history": records(hist, ["date", "sales", "onpromotion"]),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001)
