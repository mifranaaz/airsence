"""Export compact lossless ML models, CAMS grids, city summaries, and trends for Vercel Node.js APIs."""

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np

from .aqi import compute_cpcb_aqi
from .cams_loader import get_city_cams_series, load_cams_dataset
from .config import BASE_DIR, CITY_METADATA, CPCB_CATEGORY_META, MODELS_DIR
from .db import get_all_cities_summary, get_city_recent_history, init_db
from .features import FEATURE_COLUMNS

BUNDLE_DIR = BASE_DIR / "app" / "api" / "_bundle"


def _export_xgb_compact(joblib_path: Path, out_path: Path) -> None:
    model = joblib.load(joblib_path)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        model.get_booster().save_model(str(tmp_path))
        raw = json.loads(tmp_path.read_text(encoding="utf-8"))
    finally:
        tmp_path.unlink(missing_ok=True)

    base_score_raw = str(raw["learner"]["learner_model_param"]["base_score"]).strip("[]")
    base_score = float(base_score_raw)
    trees_out = []
    for t in raw["learner"]["gradient_booster"]["model"]["trees"]:
        trees_out.append({
            "left": t["left_children"],
            "right": t["right_children"],
            "feat": t["split_indices"],
            "cond": [round(float(x), 6) for x in t["split_conditions"]],
            "def_left": t["default_left"],
            "cover": [round(float(x), 4) for x in t["sum_hessian"]],
        })
    out_path.write_text(
        json.dumps({"base_score": round(base_score, 6), "trees": trees_out}, separators=(",", ":")),
        encoding="utf-8",
    )


def _export_cams_compact(scope: str, stride: int, out_path: Path) -> None:
    ds = load_cams_dataset(scope)
    lats = [round(float(x), 3) for x in ds["lats"][::stride]]
    lons_raw = ds["lons"][::stride]
    lons = [round(float(x - 360.0 if x > 180.0 else x), 3) for x in lons_raw]
    pm25 = np.round(ds["pm2p5"][:, ::stride, ::stride], 2).tolist()
    pm10 = np.round(ds["pm10"][:, ::stride, ::stride], 2).tolist()

    payload = {
        "scope": scope,
        "title": ds["title"],
        "lats": lats,
        "lons": lons,
        "timestamps": ds["timestamps"],
        "forecast_hours": ds["forecast_hours"],
        "pm25": pm25,
        "pm10": pm10,
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def export_all() -> None:
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    init_db(seed_if_empty=True)

    _export_xgb_compact(MODELS_DIR / "xgb_t1.joblib", BUNDLE_DIR / "xgb_t1.json")
    _export_xgb_compact(MODELS_DIR / "xgb_t2.joblib", BUNDLE_DIR / "xgb_t2.json")

    (BUNDLE_DIR / "feature_columns.json").write_text(
        json.dumps(FEATURE_COLUMNS, separators=(",", ":")), encoding="utf-8"
    )

    shap_global = json.loads((MODELS_DIR / "shap_global_importance.json").read_text(encoding="utf-8"))
    (BUNDLE_DIR / "shap_global.json").write_text(
        json.dumps({"global_importance": shap_global["global_importance"][:12]}, separators=(",", ":")),
        encoding="utf-8",
    )

    eval_rep = json.loads((MODELS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    eval_compact = {
        "evaluation": {
            "splits": eval_rep["splits"],
            "summary_tables": eval_rep["summary_tables"],
        }
    }
    (BUNDLE_DIR / "evaluation_summary.json").write_text(
        json.dumps(eval_compact, separators=(",", ":")), encoding="utf-8"
    )

    # Export 26 cities summary + recent 14-day history + full trends
    cities_rows = get_all_cities_summary()
    cams_india = load_cams_dataset("india")
    enriched_cities: List[Dict[str, Any]] = []
    city_recent_14d: Dict[str, List[Dict[str, Any]]] = {}
    trends_map: Dict[str, List[List[Any]]] = {}

    for r in cities_rows:
        city = r["city"]
        cams_0 = get_city_cams_series(city, "india")[0]
        cams_cpcb = compute_cpcb_aqi({"PM2.5": cams_0["pm25_ug_m3"], "PM10": cams_0["pm10_ug_m3"]}, strict_cpcb=False)
        cat = r.get("latest_bucket") or "Moderate"
        r["cams_pm25"] = cams_0["pm25_ug_m3"]
        r["cams_pm10"] = cams_0["pm10_ug_m3"]
        r["cams_aqi"] = cams_cpcb["aqi"]
        r["cams_category"] = cams_cpcb["category"]
        r["cams_color"] = cams_cpcb["color"]
        r["latest_color"] = CPCB_CATEGORY_META.get(cat, CPCB_CATEGORY_META["Moderate"])["color"]
        enriched_cities.append(r)

        hist_all = get_city_recent_history(city, days=2200)
        city_recent_14d[city] = [
            {
                "Date": h["Date"],
                "AQI": h["AQI"],
                "PM2.5": h["PM2.5"],
                "PM10": h["PM10"],
                "NO2": h["NO2"],
                "NH3": h["NH3"],
                "CO": h["CO"],
                "SO2": h["SO2"],
                "O3": h["O3"],
                "temperature": h["temperature"],
                "humidity": h["humidity"],
                "wind_speed": h["wind_speed"],
                "rainfall": h["rainfall"],
                "surface_pressure": h["surface_pressure"],
            }
            for h in hist_all[-14:]
        ]
        trends_map[city] = [
            [h["Date"], round(float(h["AQI"]), 1), round(float(h["PM2.5"]), 1)]
            for h in hist_all
            if h.get("AQI") is not None and h.get("PM2.5") is not None
        ]

    (BUNDLE_DIR / "cities_summary.json").write_text(
        json.dumps(
            {
                "cams_timestamp_utc": cams_india["timestamps"][0],
                "cities": enriched_cities,
                "city_metadata": CITY_METADATA,
                "recent_14d": city_recent_14d,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    (BUNDLE_DIR / "trends_26cities.json").write_text(
        json.dumps(trends_map, separators=(",", ":")), encoding="utf-8"
    )

    _export_cams_compact("india", stride=1, out_path=BUNDLE_DIR / "cams_india.json")
    _export_cams_compact("global", stride=2, out_path=BUNDLE_DIR / "cams_global.json")

    total_kb = sum(f.stat().st_size for f in BUNDLE_DIR.glob("*.json")) / 1024
    for f in sorted(BUNDLE_DIR.glob("*.json")):
        print(f"  {f.name}: {f.stat().st_size / 1024:.1f} KB")
    print(f"[export] Exported Vercel bundle ({total_kb:.1f} KB total) -> {BUNDLE_DIR}")


if __name__ == "__main__":
    export_all()
