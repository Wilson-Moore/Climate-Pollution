"""Flask REST API backend serving TemporalTransformer NO2 forecasts."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request

# Ensure project root is importable when running flask_api.py directly
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from model_service import ForecastEngine, NOTEBOOK_BENCHMARKS  # noqa: E402

app = Flask(__name__)
engine = ForecastEngine()


@app.get("/api/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "models_loaded": len(engine.bundles),
            "model_files": list(engine.bundles.keys()),
            "satellite_csv_loaded": engine.sat_df is not None,
        }
    )


@app.get("/api/models")
def get_models():
    return jsonify({"models": engine.list_models()})


@app.get("/api/cities")
def get_cities():
    return jsonify({"cities": engine.list_cities()})


@app.get("/api/benchmarks")
def get_benchmarks():
    return jsonify(NOTEBOOK_BENCHMARKS)


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    city = str(payload.get("city", "Berlin"))
    model_name = str(payload.get("model_name", "transformer_station_D.pt"))
    station_id = payload.get("station_id", "ALL")
    start_date = payload.get("start_date")
    forecast_days = int(payload.get("forecast_days", 30))
    use_live_weather = bool(payload.get("use_live_weather", True))
    weather_adjustments = payload.get("weather_adjustments") or {}

    try:
        result = engine.predict_rolling(
            model_name=model_name,
            city=city,
            station_id=station_id,
            start_date=start_date,
            forecast_days=forecast_days,
            use_live_weather=use_live_weather,
            weather_adjustments=weather_adjustments,
        )
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Inference failed: {exc}"}), 500


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    print(f"Starting NO2 Forecast Flask API on http://{host}:{port}")
    app.run(host=host, port=port, debug=False)
