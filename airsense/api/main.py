"""Step 9: FastAPI backend for AirSense – Explainable AQI Forecasting & Personalized Health Advisory."""

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from airsense.src.advisory import PROFILE_LABELS, analyze_hazardous_sources, get_health_advisory
from airsense.src.aqi import assign_aqi_category, compute_cpcb_aqi
from airsense.src.cams_loader import (
    get_cams_grid_payload,
    get_city_cams_series,
    get_coords_cams_series,
    load_cams_dataset,
)
from airsense.src.collect_weather import (
    fetch_live_weather_and_aq_by_coords,
    geocode_location,
    resolve_location,
)
from airsense.src.config import BASE_DIR, CITY_METADATA, CPCB_CATEGORY_META, FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from airsense.src.db import (
    get_all_cities_summary,
    get_city_recent_history,
    get_city_stations,
    get_feedback_summary,
    get_recent_forecast_logs,
    init_db,
    log_forecast,
    save_feedback,
)
from airsense.src.explain import analyze_aqi_change_reasons, explain_single_prediction
from airsense.src.features import (
    FEATURE_COLUMNS,
    REGION_MAP,
    _add_time_and_weather_interactions,
    build_lstm_sequence_for_city,
    build_single_feature_row,
)

STATE: Dict[str, Any] = {}


class AdvisoryRequest(BaseModel):
    city: Optional[str] = "Delhi"
    lat: Optional[float] = None
    lon: Optional[float] = None
    aqi: Optional[float] = Field(default=None, ge=0, le=1000)
    profile: str = Field(default="general")
    dominant_pollutant: Optional[str] = "PM2.5"
    source: str = Field(default="auto")


class CalculateAQIRequest(BaseModel):
    pm25: Optional[float] = Field(default=None, ge=0)
    pm10: Optional[float] = Field(default=None, ge=0)
    no2: Optional[float] = Field(default=None, ge=0)
    nh3: Optional[float] = Field(default=None, ge=0)
    co: Optional[float] = Field(default=None, ge=0)
    so2: Optional[float] = Field(default=None, ge=0)
    o3: Optional[float] = Field(default=None, ge=0)
    strict_cpcb: bool = False


class FeedbackRequest(BaseModel):
    city: Optional[str] = "Delhi"
    profile: str = "general"
    usefulness_rating: int = Field(ge=1, le=5)
    clarity_rating: int = Field(ge=1, le=5)
    trust_rating: int = Field(ge=1, le=5)
    would_use_daily: str = Field(default="Yes")
    comments: Optional[str] = ""


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite DB, load ML models (.joblib & .keras), and pre-warm CAMS NetCDF."""
    init_db(seed_if_empty=True)

    STATE["xgb_t1"] = joblib.load(MODELS_DIR / "xgb_t1.joblib")
    STATE["xgb_t2"] = joblib.load(MODELS_DIR / "xgb_t2.joblib")
    STATE["rf_t1"] = joblib.load(MODELS_DIR / "rf_t1.joblib")
    STATE["rf_t2"] = joblib.load(MODELS_DIR / "rf_t2.joblib")
    STATE["lstm_scaler"] = joblib.load(MODELS_DIR / "lstm_scaler.joblib")
    STATE["lstm_t1"] = joblib.load(MODELS_DIR / "lstm_t1.joblib")
    STATE["lstm_t2"] = joblib.load(MODELS_DIR / "lstm_t2.joblib")

    with open(MODELS_DIR / "evaluation_report.json", "r", encoding="utf-8") as f:
        STATE["evaluation_report"] = json.load(f)
    with open(MODELS_DIR / "shap_global_importance.json", "r", encoding="utf-8") as f:
        STATE["shap_global"] = json.load(f)
    with open(REPORTS_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        STATE["eda_summary"] = json.load(f)

    load_cams_dataset("india")
    load_cams_dataset("global")
    yield
    STATE.clear()


app = FastAPI(
    title="AirSense – Explainable AQI Forecasting & Personalized Health Advisory API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

router = APIRouter()


def _resolve_loc_or_404(
    city: str,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    state: Optional[str] = None,
    country: Optional[str] = None,
) -> Dict[str, Any]:
    loc = resolve_location(city, lat=lat, lon=lon, state=state, country=country)
    if loc is None:
        raise HTTPException(status_code=404, detail=f"Location '{city}' could not be geocoded or matched.")
    return loc


def _build_current_state(
    city: str,
    source: str = "auto",
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    state_name: Optional[str] = None,
    country: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble current pollutant & weather telemetry from Live Open-Meteo, CAMS NetCDF, or SQLite DB for ANY location."""
    loc = _resolve_loc_or_404(city, lat=lat, lon=lon, state=state_name, country=country)
    loc_name = loc["name"]
    history = get_city_recent_history(loc_name, days=30) if loc.get("is_dataset_city") else []
    latest_db = history[-1] if history else {}

    cams_series = get_coords_cams_series(loc["lat"], loc["lon"])
    cams_now = cams_series[0]

    live_data = fetch_live_weather_and_aq_by_coords(loc["lat"], loc["lon"]) if source in ("auto", "live") else None

    if live_data is not None:
        pollutants = live_data["pollutants"]
        weather_now = live_data["weather_current"]
        weather_forecast = live_data["weather_daily"]
        weather_48h_steps = live_data.get("weather_48h_steps", [])
        obs_timestamp = str(live_data["timestamp"])
        obs_date = obs_timestamp[:10]
        resolved_source = "open-meteo-live"
        if not history and live_data.get("past_daily_history"):
            history = live_data["past_daily_history"]
    elif source == "historical" and latest_db:
        pollutants = {
            "PM2.5": latest_db.get("PM2.5"),
            "PM10": latest_db.get("PM10"),
            "NO2": latest_db.get("NO2"),
            "NH3": latest_db.get("NH3"),
            "CO": latest_db.get("CO"),
            "SO2": latest_db.get("SO2"),
            "O3": latest_db.get("O3"),
        }
        weather_now = {
            "temperature": latest_db.get("temperature"),
            "humidity": latest_db.get("humidity"),
            "wind_speed": latest_db.get("wind_speed"),
            "rainfall": latest_db.get("rainfall"),
            "surface_pressure": latest_db.get("surface_pressure"),
        }
        weather_forecast = []
        weather_48h_steps = []
        obs_date = str(latest_db["Date"])
        obs_timestamp = f"{obs_date}T12:00"
        resolved_source = "sqlite-historical"
    else:
        # CAMS NetCDF 0.4deg / 1.2deg surface forecast fused with baseline gaseous & meteorological context
        pollutants = {
            "PM2.5": cams_now["pm25_ug_m3"],
            "PM10": cams_now["pm10_ug_m3"],
            "NO2": latest_db.get("NO2", 24.0),
            "NH3": latest_db.get("NH3", 16.0),
            "CO": latest_db.get("CO", 0.85),
            "SO2": latest_db.get("SO2", 10.0),
            "O3": latest_db.get("O3", 32.0),
        }
        weather_now = {
            "temperature": latest_db.get("temperature", 24.0),
            "humidity": latest_db.get("humidity", 58.0),
            "wind_speed": latest_db.get("wind_speed", 7.5),
            "rainfall": latest_db.get("rainfall", 0.0),
            "surface_pressure": latest_db.get("surface_pressure", 1013.0),
        }
        weather_forecast = []
        weather_48h_steps = []
        obs_timestamp = cams_now["timestamp_utc"]
        obs_date = obs_timestamp[:10]
        resolved_source = f"cams-{cams_now.get('cams_scope', 'india')}-netcdf"

    cpcb_result = compute_cpcb_aqi(pollutants, strict_cpcb=False)
    if cpcb_result["aqi"] is None and latest_db.get("AQI") is not None:
        fallback_aqi = float(latest_db["AQI"])
        cat = assign_aqi_category(fallback_aqi) or "Moderate"
        cpcb_result = {
            "aqi": fallback_aqi,
            "category": cat,
            "color": CPCB_CATEGORY_META[cat]["color"],
            "impact": CPCB_CATEGORY_META[cat]["impact"],
            "dominant_pollutant": latest_db.get("dominant_pollutant") or "PM2.5",
            "sub_indices": {},
            "valid_pollutant_count": 0,
            "cpcb_criteria_met": False,
        }

    if not history:
        history = [{"Date": obs_date, "AQI": cpcb_result["aqi"], "PM2.5": pollutants.get("PM2.5") or 40.0, **weather_now}]

    wind = float(weather_now.get("wind_speed") or 8.0)
    hum = float(weather_now.get("humidity") or 60.0)
    stagnation_index = round((hum / 100.0) / (wind + 1.0), 3)
    hazardous = analyze_hazardous_sources(pollutants)

    return {
        "city": loc_name,
        "meta": loc,
        "source": resolved_source,
        "observation_date": obs_date,
        "observation_timestamp": obs_timestamp,
        "pollutants": {k: (None if v is None else round(float(v), 2)) for k, v in pollutants.items()},
        "cpcb": cpcb_result,
        "weather": {k: (None if v is None else round(float(v), 2)) for k, v in weather_now.items()},
        "weather_forecast": weather_forecast,
        "weather_48h_steps": weather_48h_steps,
        "stagnation_index": stagnation_index,
        "is_stagnant": bool(wind < 8.0 and hum > 70.0),
        "hazardous_sources": hazardous,
        "cams_snapshot": cams_now,
        "cams_series": cams_series,
        "recent_history": history,
    }


def _history_to_feature_df(loc: Dict[str, Any], history: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert recent daily rows into a feature-engineered DataFrame for LSTM sequences."""
    df = pd.DataFrame(history).copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df["City"] = loc["name"]
    df["latitude"] = float(loc["lat"])
    df["longitude"] = float(loc["lon"])
    df["is_north_india"] = int(loc.get("is_north_india", 0))
    df["region_code"] = REGION_MAP.get(loc.get("region", "Central"), 4)
    for col, fill in [("PM10", 80.0), ("NO2", 25.0), ("CO", 0.9), ("SO2", 10.0), ("O3", 30.0),
                      ("temperature", 24.0), ("humidity", 58.0), ("wind_speed", 7.5), ("rainfall", 0.0), ("surface_pressure", 1013.0)]:
        if col not in df.columns:
            df[col] = fill
        df[col] = df[col].fillna(df[col].median() if df[col].notna().any() else fill)

    df["aqi_t"] = df["AQI"]
    df["pm25_t"] = df["PM2.5"]
    df["pm10_t"] = df["PM10"]
    df["no2_t"] = df["NO2"]
    df["co_t"] = df["CO"]
    df["so2_t"] = df["SO2"]
    df["o3_t"] = df["O3"]
    for lag in (1, 2, 3, 7):
        df[f"aqi_lag_{lag}"] = df["aqi_t"].shift(lag).bfill().fillna(df["aqi_t"])
        df[f"pm25_lag_{lag}"] = df["pm25_t"].shift(lag).bfill().fillna(df["pm25_t"])
    df["aqi_roll_mean_3"] = df["aqi_t"].rolling(3, min_periods=1).mean()
    df["aqi_roll_mean_7"] = df["aqi_t"].rolling(7, min_periods=1).mean()
    df["aqi_roll_std_7"] = df["aqi_t"].rolling(7, min_periods=1).std().fillna(0.0)
    df["pm25_roll_mean_3"] = df["pm25_t"].rolling(3, min_periods=1).mean()
    df["pm25_roll_mean_7"] = df["pm25_t"].rolling(7, min_periods=1).mean()
    df["aqi_delta_1d"] = (df["aqi_t"] - df["aqi_lag_1"]).fillna(0.0)
    df["pm25_delta_1d"] = (df["pm25_t"] - df["pm25_lag_1"]).fillna(0.0)
    df = _add_time_and_weather_interactions(df)
    return df.ffill().bfill().fillna(0.0)


def _predict_all_models(current_state: Dict[str, Any]) -> Dict[str, Any]:
    """Run Persistence, Random Forest, XGBoost, and LSTM using 48h forecasted meteorological features."""
    current_aqi = float(current_state["cpcb"]["aqi"])
    loc = current_state["meta"]
    w_daily = current_state.get("weather_forecast") or []

    # Incorporate forecasted Day+1 (24h) and Day+2 (48h) weather into t+1 and t+2 feature vectors
    weather_24h = w_daily[1] if len(w_daily) > 1 else current_state["weather"]
    weather_48h = w_daily[2] if len(w_daily) > 2 else weather_24h

    feat_row_24h = build_single_feature_row(
        city=current_state["city"],
        date_str=current_state["observation_date"],
        current_pollutants=current_state["pollutants"],
        current_aqi=current_aqi,
        weather_now=weather_24h,
        recent_history=current_state["recent_history"],
        location_meta=loc,
    )
    feat_row_48h = build_single_feature_row(
        city=current_state["city"],
        date_str=current_state["observation_date"],
        current_pollutants=current_state["pollutants"],
        current_aqi=current_aqi,
        weather_now=weather_48h,
        recent_history=current_state["recent_history"],
        location_meta=loc,
    )

    xgb_t1 = float(np.clip(STATE["xgb_t1"].predict(feat_row_24h)[0], 0.0, 750.0))
    xgb_t2 = float(np.clip(STATE["xgb_t2"].predict(feat_row_48h)[0], 0.0, 750.0))
    rf_t1 = float(np.clip(STATE["rf_t1"].predict(feat_row_24h)[0], 0.0, 750.0))
    rf_t2 = float(np.clip(STATE["rf_t2"].predict(feat_row_48h)[0], 0.0, 750.0))

    # Build 7-day sequence ending with forecast-weather-enriched feature row for LSTM
    hist_feat_df = _history_to_feature_df(loc, current_state["recent_history"][-14:])
    seq_df_24 = pd.concat([hist_feat_df[FEATURE_COLUMNS].tail(6), feat_row_24h[FEATURE_COLUMNS]], ignore_index=True).ffill().bfill().fillna(0.0)
    seq_tensor_24 = np.nan_to_num(build_lstm_sequence_for_city(seq_df_24, seq_len=7), nan=0.0)
    n_feat = seq_tensor_24.shape[2]
    seq_scaled_24 = np.nan_to_num(STATE["lstm_scaler"].transform(seq_tensor_24.reshape(-1, n_feat)).reshape(1, 7, n_feat), nan=0.0)

    seq_df_48 = pd.concat([hist_feat_df[FEATURE_COLUMNS].tail(6), feat_row_48h[FEATURE_COLUMNS]], ignore_index=True).ffill().bfill().fillna(0.0)
    seq_tensor_48 = np.nan_to_num(build_lstm_sequence_for_city(seq_df_48, seq_len=7), nan=0.0)
    seq_scaled_48 = np.nan_to_num(STATE["lstm_scaler"].transform(seq_tensor_48.reshape(-1, n_feat)).reshape(1, 7, n_feat), nan=0.0)

    lstm_t1 = float(np.clip(np.nan_to_num(STATE["lstm_t1"].predict(seq_scaled_24)[0], nan=current_aqi), 0.0, 750.0))
    lstm_t2 = float(np.clip(np.nan_to_num(STATE["lstm_t2"].predict(seq_scaled_48)[0], nan=current_aqi), 0.0, 750.0))

    def _pack(v1: float, v2: float) -> Dict[str, Any]:
        c1 = assign_aqi_category(v1) or "Moderate"
        c2 = assign_aqi_category(v2) or "Moderate"
        return {
            "t1_24h": {"aqi": round(v1, 1), "category": c1, "color": CPCB_CATEGORY_META[c1]["color"]},
            "t2_48h": {"aqi": round(v2, 1), "category": c2, "color": CPCB_CATEGORY_META[c2]["color"]},
        }

    return {
        "feature_row_24h": feat_row_24h,
        "feature_row_48h": feat_row_48h,
        "weather_24h_used": weather_24h,
        "weather_48h_used": weather_48h,
        "models": {
            "xgboost": _pack(xgb_t1, xgb_t2),
            "rf": _pack(rf_t1, rf_t2),
            "lstm": _pack(lstm_t1, lstm_t2),
            "persistence": _pack(current_aqi, current_aqi),
        },
    }


@router.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "models_loaded": ["xgb_t1", "xgb_t2", "rf_t1", "rf_t2", "lstm_t1", "lstm_t2"],
        "cities_count": len(CITY_METADATA),
        "cams_scopes": ["india (0.4 deg)", "global (1.2 deg)"],
    }


@router.get("/cities")
def list_cities() -> Dict[str, Any]:
    rows = get_all_cities_summary()
    cams_india = load_cams_dataset("india")
    for r in rows:
        city = r["city"]
        cams_0 = get_city_cams_series(city, "india")[0]
        r["cams_pm25"] = cams_0["pm25_ug_m3"]
        r["cams_pm10"] = cams_0["pm10_ug_m3"]
        cams_cpcb = compute_cpcb_aqi({"PM2.5": cams_0["pm25_ug_m3"], "PM10": cams_0["pm10_ug_m3"]}, strict_cpcb=False)
        r["cams_aqi"] = cams_cpcb["aqi"]
        r["cams_category"] = cams_cpcb["category"]
        r["cams_color"] = cams_cpcb["color"]
        cat = r.get("latest_bucket") or assign_aqi_category(r.get("latest_aqi")) or "Moderate"
        r["latest_color"] = CPCB_CATEGORY_META[cat]["color"]
    return {
        "count": len(rows),
        "cams_timestamp_utc": cams_india["timestamps"][0],
        "cities": rows,
    }


@router.get("/search-location")
def search_location(q: str = Query(min_length=1)) -> Dict[str, Any]:
    results = geocode_location(q, limit=6)
    return {"query": q, "count": len(results), "results": results}


@router.get("/stations")
def city_stations(city: str = Query(default="Delhi")) -> Dict[str, Any]:
    loc = _resolve_loc_or_404(city)
    stations = get_city_stations(loc["name"]) if loc.get("is_dataset_city") else []
    return {"city": loc["name"], "count": len(stations), "stations": stations}


@router.get("/current")
def current_air_quality(
    city: str = Query(default="Delhi"),
    source: str = Query(default="auto"),
    lat: Optional[float] = Query(default=None),
    lon: Optional[float] = Query(default=None),
    state: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    st = _build_current_state(city, source=source, lat=lat, lon=lon, state_name=state, country=country)
    stations = get_city_stations(st["city"]) if st["meta"].get("is_dataset_city") else []
    return {
        "city": st["city"],
        "state": st["meta"]["state"],
        "country": st["meta"].get("country", "India"),
        "region": st["meta"]["region"],
        "latitude": st["meta"]["lat"],
        "longitude": st["meta"]["lon"],
        "is_dataset_city": st["meta"].get("is_dataset_city", False),
        "source": st["source"],
        "observation_date": st["observation_date"],
        "observation_timestamp": st["observation_timestamp"],
        "server_time_utc": datetime.now(timezone.utc).isoformat(),
        "aqi": st["cpcb"]["aqi"],
        "category": st["cpcb"]["category"],
        "color": st["cpcb"]["color"],
        "impact": st["cpcb"]["impact"],
        "dominant_pollutant": st["cpcb"]["dominant_pollutant"],
        "sub_indices": st["cpcb"]["sub_indices"],
        "cpcb_criteria_met": st["cpcb"]["cpcb_criteria_met"],
        "pollutants": st["pollutants"],
        "weather": st["weather"],
        "stagnation_index": st["stagnation_index"],
        "is_stagnant": st["is_stagnant"],
        "hazardous_sources": st["hazardous_sources"],
        "cams_snapshot": st["cams_snapshot"],
        "stations": stations,
    }


@router.get("/forecast")
def forecast_aqi(
    city: str = Query(default="Delhi"),
    model: str = Query(default="xgboost"),
    source: str = Query(default="auto"),
    lat: Optional[float] = Query(default=None),
    lon: Optional[float] = Query(default=None),
    state: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    model_key = model.lower()
    if model_key not in ("xgboost", "rf", "lstm", "persistence"):
        raise HTTPException(status_code=400, detail="model must be one of: xgboost, rf, lstm, persistence")

    st = _build_current_state(city, source=source, lat=lat, lon=lon, state_name=state, country=country)
    preds = _predict_all_models(st)
    chosen = preds["models"][model_key]

    xgb_exp = explain_single_prediction(
        STATE["xgb_t1"],
        preds["feature_row_24h"],
        predicted_aqi=preds["models"]["xgboost"]["t1_24h"]["aqi"],
        horizon_label="tomorrow",
        top_k=5,
    )
    change_analysis = analyze_aqi_change_reasons(
        current_aqi=float(st["cpcb"]["aqi"]),
        forecast_24h_aqi=chosen["t1_24h"]["aqi"],
        forecast_48h_aqi=chosen["t2_48h"]["aqi"],
        pollutants=st["pollutants"],
        weather_now=st["weather"],
        weather_24h=preds["weather_24h_used"],
        weather_48h=preds["weather_48h_used"],
        recent_history=st["recent_history"],
        shap_drivers=xgb_exp["top_drivers"],
    )

    cams_curve = []
    for pt in st["cams_series"]:
        cpcb_pt = compute_cpcb_aqi({"PM2.5": pt["pm25_ug_m3"], "PM10": pt["pm10_ug_m3"]}, strict_cpcb=False)
        cams_curve.append({**pt, "cams_aqi": cpcb_pt["aqi"], "category": cpcb_pt["category"], "color": cpcb_pt["color"]})

    log_forecast(
        city=st["city"],
        model_name=model_key,
        current_aqi=float(st["cpcb"]["aqi"]),
        pred_t1=chosen["t1_24h"]["aqi"],
        pred_t2=chosen["t2_48h"]["aqi"],
        source_mode=st["source"],
        explanation_text=xgb_exp["narrative"],
    )

    return {
        "city": st["city"],
        "source": st["source"],
        "observation_date": st["observation_date"],
        "observation_timestamp": st["observation_timestamp"],
        "selected_model": model_key,
        "current": {
            "aqi": st["cpcb"]["aqi"],
            "category": st["cpcb"]["category"],
            "color": st["cpcb"]["color"],
            "dominant_pollutant": st["cpcb"]["dominant_pollutant"],
        },
        "forecast_24h": chosen["t1_24h"],
        "forecast_48h": chosen["t2_48h"],
        "all_models": preds["models"],
        "cams_48h_curve": cams_curve,
        "weather_forecast": st["weather_forecast"],
        "weather_48h_steps": st["weather_48h_steps"],
        "weather_24h_used": preds["weather_24h_used"],
        "weather_48h_used": preds["weather_48h_used"],
        "quick_explanation": xgb_exp["narrative"],
        "aqi_change_analysis": change_analysis,
    }


@router.get("/explain")
def explain_forecast(
    city: str = Query(default="Delhi"),
    horizon: str = Query(default="24h"),
    source: str = Query(default="auto"),
    lat: Optional[float] = Query(default=None),
    lon: Optional[float] = Query(default=None),
    state: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    if horizon not in ("24h", "48h"):
        raise HTTPException(status_code=400, detail="horizon must be '24h' or '48h'")

    st = _build_current_state(city, source=source, lat=lat, lon=lon, state_name=state, country=country)
    preds = _predict_all_models(st)
    if horizon == "24h":
        model_obj = STATE["xgb_t1"]
        feat_row = preds["feature_row_24h"]
        pred_val = preds["models"]["xgboost"]["t1_24h"]["aqi"]
        h_label = "tomorrow (24h)"
    else:
        model_obj = STATE["xgb_t2"]
        feat_row = preds["feature_row_48h"]
        pred_val = preds["models"]["xgboost"]["t2_48h"]["aqi"]
        h_label = "day after tomorrow (48h)"

    exp = explain_single_prediction(model_obj, feat_row, predicted_aqi=pred_val, horizon_label=h_label, top_k=10)
    change_analysis = analyze_aqi_change_reasons(
        current_aqi=float(st["cpcb"]["aqi"]),
        forecast_24h_aqi=preds["models"]["xgboost"]["t1_24h"]["aqi"],
        forecast_48h_aqi=preds["models"]["xgboost"]["t2_48h"]["aqi"],
        pollutants=st["pollutants"],
        weather_now=st["weather"],
        weather_24h=preds["weather_24h_used"],
        weather_48h=preds["weather_48h_used"],
        recent_history=st["recent_history"],
        shap_drivers=exp["top_drivers"],
    )
    return {
        "city": st["city"],
        "horizon": horizon,
        "model": "xgboost",
        "source": st["source"],
        "observation_date": st["observation_date"],
        **exp,
        "aqi_change_analysis": change_analysis,
        "global_importance": STATE["shap_global"]["global_importance"][:12],
    }


@router.get("/advisory")
def advisory_get(
    city: str = Query(default="Delhi"),
    profile: str = Query(default="general"),
    aqi: Optional[float] = Query(default=None, ge=0, le=1000),
    dominant_pollutant: Optional[str] = Query(default=None),
    source: str = Query(default="auto"),
    lat: Optional[float] = Query(default=None),
    lon: Optional[float] = Query(default=None),
) -> Dict[str, Any]:
    st = _build_current_state(city, source=source, lat=lat, lon=lon)
    if aqi is None:
        aqi_val = float(st["cpcb"]["aqi"])
        dom = dominant_pollutant or st["cpcb"]["dominant_pollutant"] or "PM2.5"
    else:
        aqi_val = float(aqi)
        dom = dominant_pollutant or st["cpcb"]["dominant_pollutant"] or "PM2.5"
    res = get_health_advisory(
        aqi_value=aqi_val,
        profile=profile,
        dominant_pollutant=dom,
        city=st["city"],
        pollutants=st["pollutants"],
    )
    res["available_profiles"] = PROFILE_LABELS
    return res


@router.post("/advisory")
def advisory_post(req: AdvisoryRequest) -> Dict[str, Any]:
    st = _build_current_state(req.city or "Delhi", source=req.source, lat=req.lat, lon=req.lon)
    if req.aqi is None:
        aqi_val = float(st["cpcb"]["aqi"])
        dom = req.dominant_pollutant or st["cpcb"]["dominant_pollutant"] or "PM2.5"
    else:
        aqi_val = float(req.aqi)
        dom = req.dominant_pollutant or st["cpcb"]["dominant_pollutant"] or "PM2.5"
    res = get_health_advisory(
        aqi_value=aqi_val,
        profile=req.profile,
        dominant_pollutant=dom,
        city=st["city"],
        pollutants=st["pollutants"],
    )
    res["available_profiles"] = PROFILE_LABELS
    return res


@router.post("/calculate-aqi")
def calculate_aqi_endpoint(req: CalculateAQIRequest) -> Dict[str, Any]:
    return compute_cpcb_aqi(
        {
            "PM2.5": req.pm25,
            "PM10": req.pm10,
            "NO2": req.no2,
            "NH3": req.nh3,
            "CO": req.co,
            "SO2": req.so2,
            "O3": req.o3,
        },
        strict_cpcb=req.strict_cpcb,
    )


@router.get("/trends")
def city_trends(
    city: str = Query(default="Delhi"),
    days: int = Query(default=365, ge=7, le=2200),
    lat: Optional[float] = Query(default=None),
    lon: Optional[float] = Query(default=None),
) -> Dict[str, Any]:
    loc = _resolve_loc_or_404(city, lat=lat, lon=lon)
    records = get_city_recent_history(loc["name"], days=days) if loc.get("is_dataset_city") else []
    has_historical_db = bool(records)

    if not records:
        live = fetch_live_weather_and_aq_by_coords(loc["lat"], loc["lon"])
        past = live.get("past_daily_history", []) if live else []
        records = [
            {
                "Date": r["Date"],
                "AQI": r["AQI"],
                "PM2.5": r["PM2.5"],
                "PM10": r["PM10"],
                "wind_speed": None,
                "temperature": None,
                "humidity": None,
                "season": "Current",
                "dominant_pollutant": compute_cpcb_aqi(r, strict_cpcb=False)["dominant_pollutant"] or "PM2.5",
            }
            for r in past
        ]

    if not records:
        return {
            "city": loc["name"],
            "has_historical_db": False,
            "days_returned": 0,
            "series": [],
            "monthly_profile": [],
            "seasonal_profile": [],
            "dominant_pollutant_counts": {},
            "correlations_with_aqi": STATE["eda_summary"]["correlations_with_aqi"],
        }

    df = pd.DataFrame(records)
    df["month"] = pd.to_datetime(df["Date"]).dt.month
    monthly_means = (
        df.groupby("month")[["AQI", "PM2.5", "temperature", "humidity", "wind_speed"]]
        .mean(numeric_only=True)
        .round(2)
        .reset_index()
        .to_dict("records")
    )
    seasonal_means = (
        df.groupby("season")[["AQI", "PM2.5", "PM10", "wind_speed"]]
        .mean(numeric_only=True)
        .round(2)
        .reset_index()
        .to_dict("records")
    )
    dom_counts = df["dominant_pollutant"].value_counts().to_dict()
    return {
        "city": loc["name"],
        "has_historical_db": has_historical_db,
        "days_returned": len(records),
        "series": records,
        "monthly_profile": monthly_means,
        "seasonal_profile": seasonal_means,
        "dominant_pollutant_counts": dom_counts,
        "correlations_with_aqi": STATE["eda_summary"]["correlations_with_aqi"],
    }


@router.get("/cams-grid")
def cams_grid(
    scope: str = Query(default="india"),
    step: int = Query(default=0, ge=0, le=8),
) -> Dict[str, Any]:
    if scope not in ("india", "global"):
        raise HTTPException(status_code=400, detail="scope must be 'india' or 'global'")
    return get_cams_grid_payload(scope=scope, step_index=step)


@router.get("/evaluation")
def evaluation_overview() -> Dict[str, Any]:
    return {
        "evaluation": STATE["evaluation_report"],
        "eda": STATE["eda_summary"],
    }


@router.get("/forecast-logs")
def forecast_logs(limit: int = Query(default=10, ge=1, le=50)) -> Dict[str, Any]:
    return {"logs": get_recent_forecast_logs(limit=limit)}


@router.get("/feedback")
def feedback_list() -> Dict[str, Any]:
    return get_feedback_summary()


@router.post("/feedback")
def feedback_submit(req: FeedbackRequest) -> Dict[str, Any]:
    saved = save_feedback(req.model_dump())
    return {"status": "saved", "entry": saved, "summary": get_feedback_summary()["stats"]}


app.include_router(router)
app.include_router(router, prefix="/api")


DIST_DIR = BASE_DIR / "app" / "dist"
if (DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")


@app.get("/")
def serve_frontend():
    index_file = DIST_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "AirSense API running. Build frontend in airsense/app or visit /docs."}
