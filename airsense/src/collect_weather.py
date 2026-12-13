"""Historical, geocoding, 48-hour forecast weather, and live air-quality collectors via Open-Meteo APIs."""

import time
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from .aqi import compute_cpcb_aqi
from .config import CITY_DAY_CSV, CITY_METADATA, WEATHER_CSV

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPEN_METEO_GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"

EXTRA_INDIAN_LOCATIONS: Dict[str, Dict[str, Any]] = {
    "Pune": {"lat": 18.5204, "lon": 73.8567, "state": "Maharashtra", "country": "India"},
    "Surat": {"lat": 21.1702, "lon": 72.8311, "state": "Gujarat", "country": "India"},
    "Kanpur": {"lat": 26.4499, "lon": 80.3319, "state": "Uttar Pradesh", "country": "India"},
    "Nagpur": {"lat": 21.1458, "lon": 79.0882, "state": "Maharashtra", "country": "India"},
    "Indore": {"lat": 22.7196, "lon": 75.8577, "state": "Madhya Pradesh", "country": "India"},
    "Varanasi": {"lat": 25.3176, "lon": 82.9739, "state": "Uttar Pradesh", "country": "India"},
    "Agra": {"lat": 27.1767, "lon": 78.0081, "state": "Uttar Pradesh", "country": "India"},
    "Noida": {"lat": 28.5355, "lon": 77.3910, "state": "Uttar Pradesh", "country": "India"},
    "Ghaziabad": {"lat": 28.6692, "lon": 77.4538, "state": "Uttar Pradesh", "country": "India"},
    "Faridabad": {"lat": 28.4089, "lon": 77.3178, "state": "Haryana", "country": "India"},
    "Vadodara": {"lat": 22.3072, "lon": 73.1812, "state": "Gujarat", "country": "India"},
    "Nashik": {"lat": 19.9975, "lon": 73.7898, "state": "Maharashtra", "country": "India"},
    "Ludhiana": {"lat": 30.9010, "lon": 75.8573, "state": "Punjab", "country": "India"},
    "Bhubaneswar": {"lat": 20.2961, "lon": 85.8245, "state": "Odisha", "country": "India"},
    "Ranchi": {"lat": 23.3441, "lon": 85.3096, "state": "Jharkhand", "country": "India"},
    "Dehradun": {"lat": 30.3165, "lon": 78.0322, "state": "Uttarakhand", "country": "India"},
    "Mysuru": {"lat": 12.2958, "lon": 76.6394, "state": "Karnataka", "country": "India"},
    "Madurai": {"lat": 9.9252, "lon": 78.1198, "state": "Tamil Nadu", "country": "India"},
}


def collect_historical_weather(
    start_date: str = "2015-01-01",
    end_date: str = "2020-07-01",
    force: bool = False,
) -> pd.DataFrame:
    """Fetch daily meteorological variables for all 26 cities in city_day.csv."""
    if WEATHER_CSV.exists() and not force:
        existing = pd.read_csv(WEATHER_CSV)
        if existing["City"].nunique() == len(CITY_METADATA):
            return existing

    aqi_df = pd.read_csv(CITY_DAY_CSV, usecols=["City", "Date"])
    city_ranges = aqi_df.groupby("City")["Date"].agg(["min", "max"]).to_dict("index")

    frames: List[pd.DataFrame] = []
    done_cities = set()
    if WEATHER_CSV.exists() and not force:
        existing = pd.read_csv(WEATHER_CSV)
        if not existing.empty:
            frames.append(existing)
            done_cities = set(existing["City"].unique())

    session = requests.Session()
    for city, meta in CITY_METADATA.items():
        if city in done_cities:
            continue
        c_range = city_ranges.get(city, {"min": start_date, "max": end_date})
        c_start = max(start_date, str(c_range["min"]))
        c_end = min(end_date, str(c_range["max"]))
        params = {
            "latitude": meta["lat"],
            "longitude": meta["lon"],
            "start_date": c_start,
            "end_date": c_end,
            "daily": ",".join([
                "temperature_2m_mean",
                "relative_humidity_2m_mean",
                "wind_speed_10m_mean",
                "precipitation_sum",
                "surface_pressure_mean",
                "wind_direction_10m_dominant",
            ]),
            "timezone": "Asia/Kolkata",
        }
        last_err: Optional[Exception] = None
        for attempt in range(6):
            try:
                resp = session.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=30)
                if resp.status_code == 429:
                    wait_s = int(resp.headers.get("Retry-After", 25 * (attempt + 1)))
                    print(f"[weather] Rate-limited on {city}; waiting {wait_s}s...")
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                daily = payload["daily"]
                city_df = pd.DataFrame({
                    "City": city,
                    "Date": daily["time"],
                    "temperature": daily["temperature_2m_mean"],
                    "humidity": daily["relative_humidity_2m_mean"],
                    "wind_speed": daily["wind_speed_10m_mean"],
                    "rainfall": daily["precipitation_sum"],
                    "surface_pressure": daily["surface_pressure_mean"],
                    "wind_direction": daily["wind_direction_10m_dominant"],
                })
                frames.append(city_df)
                WEATHER_CSV.parent.mkdir(parents=True, exist_ok=True)
                pd.concat(frames, ignore_index=True).to_csv(WEATHER_CSV, index=False)
                print(f"[weather] {city}: {len(city_df)} days ({c_start} -> {c_end})")
                break
            except Exception as exc:
                last_err = exc
                time.sleep(3.0 * (attempt + 1))
        else:
            raise RuntimeError(f"Failed fetching historical weather for {city}: {last_err}")
        time.sleep(2.5)

    full_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["City", "Date"])
    WEATHER_CSV.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(WEATHER_CSV, index=False)
    return full_df


def geocode_location(query: str, limit: int = 6, timeout: int = 5) -> List[Dict[str, Any]]:
    """Search global cities/locations via Open-Meteo Geocoding with local dataset fallback."""
    q = query.strip()
    if not q:
        return []

    matches: List[Dict[str, Any]] = []
    seen_keys = set()

    for city, meta in CITY_METADATA.items():
        if q.lower() in city.lower():
            key = (city.lower(), meta["state"].lower())
            seen_keys.add(key)
            matches.append({
                "name": city,
                "state": meta["state"],
                "country": "India",
                "latitude": meta["lat"],
                "longitude": meta["lon"],
                "region": meta["region"],
                "is_dataset_city": True,
            })

    try:
        resp = requests.get(
            OPEN_METEO_GEO_URL,
            params={"name": q, "count": limit, "language": "en", "format": "json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        for r in resp.json().get("results", []):
            name = r.get("name", "")
            admin1 = r.get("admin1") or ""
            country = r.get("country") or ""
            key = (name.lower(), admin1.lower())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            matches.append({
                "name": name,
                "state": admin1 or country,
                "country": country,
                "latitude": round(float(r["latitude"]), 4),
                "longitude": round(float(r["longitude"]), 4),
                "region": "North" if (country == "India" and float(r["latitude"]) >= 25.0) else country or "Global",
                "is_dataset_city": name in CITY_METADATA,
            })
    except Exception:
        for city, meta in EXTRA_INDIAN_LOCATIONS.items():
            if q.lower() in city.lower():
                key = (city.lower(), meta["state"].lower())
                if key not in seen_keys:
                    seen_keys.add(key)
                    matches.append({
                        "name": city,
                        "state": meta["state"],
                        "country": meta["country"],
                        "latitude": meta["lat"],
                        "longitude": meta["lon"],
                        "region": "India",
                        "is_dataset_city": False,
                    })

    return matches[:limit]


def resolve_location(
    city: str,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    state: Optional[str] = None,
    country: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve a city name or explicit coordinates into standardized location metadata."""
    clean_name = city.strip()
    if lat is not None and lon is not None:
        is_india = 6.0 <= lat <= 37.5 and 68.0 <= lon <= 97.5
        return {
            "name": clean_name or f"Location ({lat:.2f}, {lon:.2f})",
            "lat": float(lat),
            "lon": float(lon),
            "state": state or ("India" if is_india else "Global"),
            "country": country or ("India" if is_india else "Global"),
            "region": "North" if (is_india and lat >= 25.0) else ("South" if is_india else "Global"),
            "is_north_india": 1 if (is_india and lat >= 25.0) else 0,
            "is_dataset_city": clean_name in CITY_METADATA,
        }

    for c, meta in CITY_METADATA.items():
        if c.lower() == clean_name.lower():
            return {
                "name": c,
                "lat": meta["lat"],
                "lon": meta["lon"],
                "state": meta["state"],
                "country": "India",
                "region": meta["region"],
                "is_north_india": meta["is_north_india"],
                "is_dataset_city": True,
            }

    for c, meta in EXTRA_INDIAN_LOCATIONS.items():
        if c.lower() == clean_name.lower():
            return {
                "name": c,
                "lat": meta["lat"],
                "lon": meta["lon"],
                "state": meta["state"],
                "country": meta["country"],
                "region": "North" if meta["lat"] >= 25.0 else "South",
                "is_north_india": 1 if meta["lat"] >= 25.0 else 0,
                "is_dataset_city": False,
            }

    geo = geocode_location(clean_name, limit=1)
    if geo:
        top = geo[0]
        is_india = top.get("country") == "India" or (6.0 <= top["latitude"] <= 37.5 and 68.0 <= top["longitude"] <= 97.5)
        return {
            "name": top["name"],
            "lat": float(top["latitude"]),
            "lon": float(top["longitude"]),
            "state": top.get("state") or top.get("country") or "Global",
            "country": top.get("country") or "Global",
            "region": top.get("region") or "Global",
            "is_north_india": 1 if (is_india and top["latitude"] >= 25.0) else 0,
            "is_dataset_city": top["name"] in CITY_METADATA,
        }
    return None


def fetch_live_weather_and_aq_by_coords(
    lat: float,
    lon: float,
    timeout: int = 10,
) -> Optional[Dict[str, Any]]:
    """Fetch live AQ, 7-day past daily AQ history, and 48-hour hourly/daily weather forecast for any (lat, lon)."""
    try:
        w_resp = requests.get(
            OPEN_METEO_FORECAST_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,surface_pressure,wind_direction_10m",
                "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,surface_pressure",
                "daily": "temperature_2m_mean,relative_humidity_2m_mean,wind_speed_10m_mean,precipitation_sum,surface_pressure_mean",
                "past_days": 7,
                "forecast_days": 4,
                "timezone": "auto",
            },
            timeout=timeout,
        )
        w_resp.raise_for_status()
        w_data = w_resp.json()

        aq_resp = requests.get(
            OPEN_METEO_AQ_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone,ammonia,dust",
                "hourly": "pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone,ammonia",
                "past_days": 7,
                "forecast_days": 3,
                "timezone": "auto",
            },
            timeout=timeout,
        )
        aq_resp.raise_for_status()
        aq_data = aq_resp.json()

        cur_w = w_data.get("current", {})
        daily_w = w_data.get("daily", {})
        hourly_w = w_data.get("hourly", {})
        cur_aq = aq_data.get("current", {})
        hourly_aq = aq_data.get("hourly", {})

        co_ug = cur_aq.get("carbon_monoxide")
        co_mg = round(float(co_ug) / 1000.0, 3) if co_ug is not None else None

        aq_times = hourly_aq.get("time", [])
        past_daily_history: List[Dict[str, Any]] = []
        if aq_times:
            co_raw = hourly_aq.get("carbon_monoxide") or [None] * len(aq_times)
            aq_df = pd.DataFrame({
                "date": [t[:10] for t in aq_times],
                "PM2.5": pd.to_numeric(hourly_aq.get("pm2_5") or [None] * len(aq_times), errors="coerce"),
                "PM10": pd.to_numeric(hourly_aq.get("pm10") or [None] * len(aq_times), errors="coerce"),
                "NO2": pd.to_numeric(hourly_aq.get("nitrogen_dioxide") or [None] * len(aq_times), errors="coerce"),
                "SO2": pd.to_numeric(hourly_aq.get("sulphur_dioxide") or [None] * len(aq_times), errors="coerce"),
                "CO": pd.to_numeric([None if v is None else float(v) / 1000.0 for v in co_raw], errors="coerce"),
                "O3": pd.to_numeric(hourly_aq.get("ozone") or [None] * len(aq_times), errors="coerce"),
                "NH3": pd.to_numeric(hourly_aq.get("ammonia") or [None] * len(aq_times), errors="coerce"),
            })
            cur_date_str = str(cur_aq.get("time") or cur_w.get("time") or "")[:10]
            daily_grp = aq_df[aq_df["date"] <= cur_date_str].groupby("date", as_index=False).mean(numeric_only=True)
            for _, row in daily_grp.iterrows():
                pols = {
                    col: (None if col not in row or pd.isna(row[col]) else float(row[col]))
                    for col in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3")
                }
                cpcb_day = compute_cpcb_aqi(pols, strict_cpcb=False)
                if cpcb_day["aqi"] is not None:
                    past_daily_history.append({
                        "Date": row["date"],
                        **pols,
                        "AQI": float(cpcb_day["aqi"]),
                    })

        cur_time_str = str(cur_w.get("time") or "")
        hw_times = hourly_w.get("time", [])
        weather_48h_steps: List[Dict[str, Any]] = []
        if hw_times:
            start_idx = 0
            for idx, ts in enumerate(hw_times):
                if ts >= cur_time_str[:13]:
                    start_idx = idx
                    break
            for offset in range(0, 49, 6):
                idx = start_idx + offset
                if idx < len(hw_times):
                    t_val = hourly_w["temperature_2m"][idx]
                    h_val = hourly_w["relative_humidity_2m"][idx]
                    w_val = hourly_w["wind_speed_10m"][idx]
                    r_val = hourly_w["precipitation"][idx]
                    p_val = hourly_w["surface_pressure"][idx]
                    stag = round(((float(h_val or 60) / 100.0) / (float(w_val or 8) + 1.0)), 3)
                    weather_48h_steps.append({
                        "forecast_hour": offset,
                        "timestamp": hw_times[idx],
                        "temperature": None if t_val is None else round(float(t_val), 1),
                        "humidity": None if h_val is None else round(float(h_val), 0),
                        "wind_speed": None if w_val is None else round(float(w_val), 1),
                        "rainfall": None if r_val is None else round(float(r_val), 2),
                        "surface_pressure": None if p_val is None else round(float(p_val), 1),
                        "stagnation_index": stag,
                    })

        cur_date_only = cur_time_str[:10]
        daily_forecast_list = []
        for i, d_str in enumerate(daily_w.get("time", [])):
            if d_str >= cur_date_only:
                daily_forecast_list.append({
                    "date": d_str,
                    "temperature": daily_w["temperature_2m_mean"][i],
                    "humidity": daily_w["relative_humidity_2m_mean"][i],
                    "wind_speed": daily_w["wind_speed_10m_mean"][i],
                    "rainfall": daily_w["precipitation_sum"][i],
                    "surface_pressure": daily_w["surface_pressure_mean"][i],
                })

        return {
            "source": "open-meteo-live",
            "timestamp": cur_aq.get("time") or cur_w.get("time"),
            "pollutants": {
                "PM2.5": cur_aq.get("pm2_5"),
                "PM10": cur_aq.get("pm10"),
                "NO2": cur_aq.get("nitrogen_dioxide"),
                "SO2": cur_aq.get("sulphur_dioxide"),
                "CO": co_mg,
                "O3": cur_aq.get("ozone"),
                "NH3": cur_aq.get("ammonia"),
            },
            "weather_current": {
                "temperature": cur_w.get("temperature_2m"),
                "humidity": cur_w.get("relative_humidity_2m"),
                "wind_speed": cur_w.get("wind_speed_10m"),
                "rainfall": cur_w.get("precipitation"),
                "surface_pressure": cur_w.get("surface_pressure"),
            },
            "weather_daily": daily_forecast_list[:4],
            "weather_48h_steps": weather_48h_steps,
            "past_daily_history": past_daily_history,
        }
    except Exception:
        return None


def fetch_live_weather_and_aq(city: str, timeout: int = 6) -> Optional[Dict[str, Any]]:
    """Convenience wrapper resolving a named city and fetching live AQ + 48h weather."""
    loc = resolve_location(city)
    if loc is None:
        return None
    return fetch_live_weather_and_aq_by_coords(loc["lat"], loc["lon"], timeout=timeout)


if __name__ == "__main__":
    collect_historical_weather()
