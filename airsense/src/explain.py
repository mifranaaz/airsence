"""Step 7: SHAP Explainability Engine and plain-language forecast narrative generator."""

import json
from typing import Any, Dict, List, Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .aqi import assign_aqi_category
from .config import FIGURES_DIR, MODELS_DIR
from .features import FEATURE_COLUMNS, HUMAN_FEATURE_NAMES


def _format_feature_value(feat: str, val: float) -> str:
    """Format raw feature value nicely for human explanation."""
    if feat in ("aqi_t", "aqi_lag_1", "aqi_lag_2", "aqi_lag_3", "aqi_lag_7", "aqi_roll_mean_3", "aqi_roll_mean_7"):
        return f"{val:.0f}"
    if feat in ("pm25_t", "pm10_t", "pm25_lag_1", "pm25_roll_mean_3", "pm25_roll_mean_7"):
        return f"{val:.1f} ug/m3"
    if feat == "temperature":
        return f"{val:.1f} C"
    if feat == "humidity":
        return f"{val:.0f}%"
    if feat == "wind_speed":
        return f"{val:.1f} km/h"
    if feat == "rainfall":
        return f"{val:.1f} mm"
    if feat in ("festival_flag", "crop_burning_flag", "stagnation_flag", "rain_washout_flag", "is_weekend", "is_north_india"):
        return "active" if val >= 0.5 else "inactive"
    return f"{val:.2f}"


def generate_plain_language_reason(
    shap_items: List[Dict[str, Any]],
    predicted_aqi: float,
    horizon_label: str = "tomorrow",
) -> str:
    """Convert top positive and negative SHAP drivers into a plain-language explanation."""
    pos = [x for x in shap_items if x["shap_value"] > 1.5][:3]
    neg = [x for x in shap_items if x["shap_value"] < -1.5][:2]
    category = assign_aqi_category(predicted_aqi) or "Moderate"

    def _phrase(item: Dict[str, Any]) -> str:
        feat = item["feature"]
        label = HUMAN_FEATURE_NAMES.get(feat, feat)
        val_str = _format_feature_value(feat, item["value"])
        if val_str in ("active", "inactive"):
            return f"{label} ({val_str})"
        return f"{label} ({val_str})"

    if pos:
        up_str = " and ".join(_phrase(x) for x in pos[:2])
        if len(pos) > 2:
            up_str += f", along with {_phrase(pos[2])}"
        sentence = (
            f"Elevated {up_str} pushed {horizon_label}'s forecast up toward "
            f"{predicted_aqi:.0f} ({category})"
        )
    else:
        sentence = f"Moderate baseline pollutant persistence places {horizon_label}'s forecast at {predicted_aqi:.0f} ({category})"

    if neg:
        down_str = " and ".join(_phrase(x) for x in neg)
        sentence += f", partially offset by {down_str}."
    else:
        sentence += "."
    return sentence


def explain_single_prediction(
    model: Any,
    feature_row_df: pd.DataFrame,
    predicted_aqi: float,
    horizon_label: str = "tomorrow",
    top_k: int = 8,
) -> Dict[str, Any]:
    """Compute exact TreeExplainer SHAP values for one prediction row."""
    X_row = feature_row_df[FEATURE_COLUMNS]
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_row)
    if isinstance(sv, list):
        sv = sv[0]
    shap_vec = np.asarray(sv).reshape(-1)
    base_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    items: List[Dict[str, Any]] = []
    for idx, feat in enumerate(FEATURE_COLUMNS):
        sval = float(shap_vec[idx])
        fval = float(X_row.iloc[0, idx])
        items.append({
            "feature": feat,
            "label": HUMAN_FEATURE_NAMES.get(feat, feat),
            "value": round(fval, 3),
            "value_display": _format_feature_value(feat, fval),
            "shap_value": round(sval, 2),
            "abs_shap": round(abs(sval), 2),
            "direction": "up" if sval >= 0 else "down",
        })

    items_sorted = sorted(items, key=lambda d: d["abs_shap"], reverse=True)
    narrative = generate_plain_language_reason(items_sorted, predicted_aqi, horizon_label=horizon_label)

    return {
        "base_value": round(base_val, 2),
        "predicted_aqi": round(float(predicted_aqi), 1),
        "narrative": narrative,
        "top_drivers": items_sorted[:top_k],
        "all_drivers_sum": round(float(base_val + shap_vec.sum()), 1),
    }


def analyze_aqi_change_reasons(
    current_aqi: float,
    forecast_24h_aqi: float,
    forecast_48h_aqi: float,
    pollutants: Dict[str, Optional[float]],
    weather_now: Dict[str, Optional[float]],
    weather_24h: Dict[str, Optional[float]],
    weather_48h: Dict[str, Optional[float]],
    recent_history: List[Dict[str, Any]],
    shap_drivers: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Explain why AQI increased or decreased today and why it may rise or fall over the next 48h."""
    hist_aqis = [float(r["AQI"]) for r in recent_history if r.get("AQI") is not None]
    yest_aqi = hist_aqis[-2] if len(hist_aqis) >= 2 and abs(hist_aqis[-1] - current_aqi) < 1.0 else (hist_aqis[-1] if hist_aqis else current_aqi)
    avg7_aqi = float(np.mean(hist_aqis[-7:])) if hist_aqis else current_aqi

    delta_yest = round(float(current_aqi - yest_aqi), 1)
    delta_7d = round(float(current_aqi - avg7_aqi), 1)

    if delta_yest >= 5:
        obs_dir = "increased"
        obs_head = f"Current AQI increased by +{delta_yest:.0f} points vs yesterday ({yest_aqi:.0f} → {current_aqi:.0f})."
    elif delta_yest <= -5:
        obs_dir = "decreased"
        obs_head = f"Current AQI decreased by {delta_yest:.0f} points vs yesterday ({yest_aqi:.0f} → {current_aqi:.0f})."
    else:
        obs_dir = "steady"
        obs_head = f"Current AQI is steady ({current_aqi:.0f}, within ±5 points of yesterday's {yest_aqi:.0f})."

    wind_now = float(weather_now.get("wind_speed") or 8.0)
    hum_now = float(weather_now.get("humidity") or 60.0)
    temp_now = float(weather_now.get("temperature") or 24.0)
    rain_now = float(weather_now.get("rainfall") or 0.0)

    pm25 = float(pollutants.get("PM2.5") or 0.0)
    pm10 = float(pollutants.get("PM10") or 0.0)
    no2 = float(pollutants.get("NO2") or 0.0)
    so2 = float(pollutants.get("SO2") or 0.0)
    co = float(pollutants.get("CO") or 0.0)
    o3 = float(pollutants.get("O3") or 0.0)

    observed_reasons: List[Dict[str, str]] = []
    if wind_now < 8.0:
        observed_reasons.append({
            "factor": "Weak Surface Winds & Stagnation",
            "impact": "increases AQI",
            "why": f"Wind speed is low ({wind_now:.1f} km/h), preventing horizontal dispersion so vehicle and factory emissions accumulate near street level.",
        })
    elif wind_now >= 14.0:
        observed_reasons.append({
            "factor": "Stronger Atmospheric Ventilation",
            "impact": "decreases AQI",
            "why": f"Elevated winds ({wind_now:.1f} km/h) actively disperse local particulate plumes and dilute pollutant concentrations.",
        })

    if rain_now >= 1.5:
        observed_reasons.append({
            "factor": "Rainfall Wet Deposition",
            "impact": "decreases AQI",
            "why": f"Recent precipitation ({rain_now:.1f} mm) washes suspended PM2.5 and coarse dust particles out of the lower atmosphere.",
        })

    if hum_now >= 70.0:
        observed_reasons.append({
            "factor": "High Humidity Aerosol Growth",
            "impact": "increases AQI",
            "why": f"High relative humidity ({hum_now:.0f}%) causes fine particulates to absorb moisture, swell, and convert gaseous SO2/NO2 into secondary aerosols.",
        })

    if temp_now <= 16.0:
        observed_reasons.append({
            "factor": "Cool Surface Inversion Layer",
            "impact": "increases AQI",
            "why": f"Cool surface air ({temp_now:.1f}°C) suppresses vertical convection, capping smoke and exhaust within a shallow boundary layer.",
        })

    if no2 >= 40.0 or co >= 1.2:
        observed_reasons.append({
            "factor": "Elevated Vehicular Exhaust Load",
            "impact": "increases AQI",
            "why": f"Traffic-linked NO2 ({no2:.1f} µg/m³) and CO ({co:.2f} mg/m³) indicate heavy tailpipe emissions in congested corridors.",
        })
    if so2 >= 30.0:
        observed_reasons.append({
            "factor": "Industrial / Combustion SO2 Plumes",
            "impact": "increases AQI",
            "why": f"Elevated SO2 ({so2:.1f} µg/m³) points to fossil-fuel power generation, kilns, or industrial stack emissions.",
        })
    if pm25 >= 60.0 or pm10 >= 100.0:
        observed_reasons.append({
            "factor": "Accumulated Fine & Coarse Impurities",
            "impact": "increases AQI",
            "why": f"Suspended PM2.5 ({pm25:.1f} µg/m³) and PM10 ({pm10:.1f} µg/m³) dominate the CPCB sub-index from smoke, soot, and resuspended dust.",
        })
    if o3 >= 80.0:
        observed_reasons.append({
            "factor": "Sunlight-Driven Ozone Formation",
            "impact": "increases AQI",
            "why": f"Elevated O3 ({o3:.1f} µg/m³) occurs when warm sunlight photochemically reacts with vehicle NOx and VOCs.",
        })
    if not observed_reasons:
        observed_reasons.append({
            "factor": "Balanced Dispersion & Moderate Emissions",
            "impact": "stabilizes AQI",
            "why": f"Current wind ({wind_now:.1f} km/h), humidity ({hum_now:.0f}%), and moderate emissions keep air quality near its 7-day baseline ({avg7_aqi:.0f}).",
        })

    # Forecasted 24h-48h change analysis
    peak_fc = forecast_48h_aqi if abs(forecast_48h_aqi - current_aqi) > abs(forecast_24h_aqi - current_aqi) else forecast_24h_aqi
    delta_24 = round(float(forecast_24h_aqi - current_aqi), 1)
    delta_48 = round(float(forecast_48h_aqi - current_aqi), 1)

    if peak_fc - current_aqi >= 6:
        fc_dir = "increase"
        fc_head = f"Forecast indicates AQI can rise up to {peak_fc:.0f} (+{peak_fc - current_aqi:.0f} pts) over the next 24–48 hours."
    elif peak_fc - current_aqi <= -6:
        fc_dir = "decrease"
        fc_head = f"Forecast indicates AQI can improve down to {peak_fc:.0f} ({peak_fc - current_aqi:.0f} pts) over the next 24–48 hours."
    else:
        fc_dir = "steady"
        fc_head = f"Forecast expects relatively steady AQI ({forecast_24h_aqi:.0f} at 24h, {forecast_48h_aqi:.0f} at 48h)."

    w_fut_wind = float(weather_48h.get("wind_speed") or weather_24h.get("wind_speed") or wind_now)
    w_fut_hum = float(weather_48h.get("humidity") or weather_24h.get("humidity") or hum_now)
    w_fut_rain = max(float(weather_24h.get("rainfall") or 0.0), float(weather_48h.get("rainfall") or 0.0))
    w_fut_temp = float(weather_48h.get("temperature") or weather_24h.get("temperature") or temp_now)

    forecast_reasons: List[Dict[str, str]] = []
    if w_fut_wind < wind_now - 1.5 or w_fut_wind < 7.5:
        forecast_reasons.append({
            "factor": "Forecasted Wind Slowdown / Calm Trap",
            "impact": "can push AQI higher",
            "why": f"Forecasted wind ({w_fut_wind:.1f} km/h vs current {wind_now:.1f} km/h) weakens atmospheric mixing, allowing daily traffic and industrial smoke to build up.",
        })
    elif w_fut_wind > wind_now + 2.5 or w_fut_wind >= 13.0:
        forecast_reasons.append({
            "factor": "Forecasted Wind Strengthening",
            "impact": "can pull AQI lower",
            "why": f"Wind speed is forecast to strengthen to {w_fut_wind:.1f} km/h, sweeping trapped pollutants away from the urban boundary layer.",
        })

    if w_fut_rain >= 1.5:
        forecast_reasons.append({
            "factor": "Forecasted Rain Washout",
            "impact": "can pull AQI lower",
            "why": f"Up to {w_fut_rain:.1f} mm of forecasted rainfall can scrub fine particulates and road dust from the air.",
        })

    if w_fut_hum >= 72.0:
        forecast_reasons.append({
            "factor": "Forecasted High Moisture & Haze",
            "impact": "can push AQI higher",
            "why": f"Forecasted humidity ({w_fut_hum:.0f}%) slows dispersion and promotes secondary haze formation when paired with morning/evening emissions.",
        })

    if w_fut_temp < temp_now - 2.0 or w_fut_temp <= 15.0:
        forecast_reasons.append({
            "factor": "Overnight / Cooler Boundary Layer Compression",
            "impact": "can push AQI higher",
            "why": f"Cooler forecasted temperatures ({w_fut_temp:.1f}°C) lower the mixing ceiling, concentrating emissions closer to breathing height.",
        })

    if shap_drivers:
        top_up = next((d for d in shap_drivers if d["shap_value"] > 2.0), None)
        top_dn = next((d for d in shap_drivers if d["shap_value"] < -2.0), None)
        if top_up:
            forecast_reasons.append({
                "factor": f"ML Feature Persistence ({top_up['label']})",
                "impact": f"+{top_up['shap_value']:.1f} AQI (SHAP)",
                "why": f"Multi-day pollutant carryover ({top_up['value_display']}) strongly sustains elevated baseline AQI unless disrupted by wind or rain.",
            })
        if top_dn:
            forecast_reasons.append({
                "factor": f"ML Mitigating Driver ({top_dn['label']})",
                "impact": f"{top_dn['shap_value']:.1f} AQI (SHAP)",
                "why": f"Favorable {top_dn['label']} ({top_dn['value_display']}) acts as a downward force on the predicted AQI.",
            })

    return {
        "observed_change": {
            "yesterday_aqi": round(yest_aqi, 1),
            "avg_7d_aqi": round(avg7_aqi, 1),
            "delta_vs_yesterday": delta_yest,
            "delta_vs_7d_avg": delta_7d,
            "direction": obs_dir,
            "headline": obs_head,
            "reasons": observed_reasons[:4],
        },
        "forecast_change": {
            "delta_24h": delta_24,
            "delta_48h": delta_48,
            "direction": fc_dir,
            "headline": fc_head,
            "reasons": forecast_reasons[:4],
        },
    }


def generate_global_shap_artifacts(
    model_path: Optional[str] = None,
    sample_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Compute global SHAP summary plot & feature importance JSON for the best tree model."""
    m_path = model_path or (MODELS_DIR / "xgb_t1.joblib")
    model = joblib.load(m_path)
    if sample_df is None:
        from .config import FEATURES_CSV
        df = pd.read_csv(FEATURES_CSV)
        sample_df = df[df["Date"] >= "2019-01-01"].sample(min(1000, len(df)), random_state=42)

    X_sample = sample_df[FEATURE_COLUMNS]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_sample, max_display=16, show=False)
    plt.title("Global SHAP Feature Impact on Next-Day AQI Forecast (XGBoost)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_signed = shap_values.mean(axis=0)
    importance = [
        {
            "feature": feat,
            "label": HUMAN_FEATURE_NAMES.get(feat, feat),
            "mean_abs_shap": round(float(mean_abs[i]), 3),
            "mean_signed_shap": round(float(mean_signed[i]), 3),
        }
        for i, feat in enumerate(FEATURE_COLUMNS)
    ]
    importance.sort(key=lambda d: d["mean_abs_shap"], reverse=True)

    payload = {
        "model_file": str(m_path),
        "sample_size": int(len(X_sample)),
        "global_importance": importance,
    }
    with open(MODELS_DIR / "shap_global_importance.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[explain] Saved SHAP summary plot and global importance ({len(X_sample)} samples).")
    return payload
