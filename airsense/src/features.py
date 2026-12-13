"""Step 5: Causal time, lag, rolling, and weather interaction feature engineering."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import CITY_METADATA, CLEANED_CSV, DIWALI_DATES, FEATURES_CSV

SEASON_MAP = {"Winter": 0, "Summer": 1, "Monsoon": 2, "Post-Monsoon": 3}
REGION_MAP = {"North": 0, "South": 1, "West": 2, "East": 3, "Central": 4, "Northeast": 5}

FEATURE_COLUMNS: List[str] = [
    # Current observed pollutants & AQI on day t
    "aqi_t",
    "pm25_t",
    "pm10_t",
    "no2_t",
    "co_t",
    "so2_t",
    "o3_t",
    # Lags (1, 2, 3, 7 days)
    "aqi_lag_1",
    "aqi_lag_2",
    "aqi_lag_3",
    "aqi_lag_7",
    "pm25_lag_1",
    "pm25_lag_2",
    "pm25_lag_3",
    "pm25_lag_7",
    # Rolling statistics (3-day and 7-day causal windows)
    "aqi_roll_mean_3",
    "aqi_roll_mean_7",
    "aqi_roll_std_7",
    "pm25_roll_mean_3",
    "pm25_roll_mean_7",
    "aqi_delta_1d",
    "pm25_delta_1d",
    # Time & festival features
    "month",
    "day_of_week",
    "day_of_year",
    "month_sin",
    "month_cos",
    "is_weekend",
    "season_code",
    "festival_flag",
    "crop_burning_flag",
    # Weather & meteorological interaction features
    "temperature",
    "humidity",
    "wind_speed",
    "rainfall",
    "surface_pressure",
    "low_wind_high_humidity",
    "stagnation_flag",
    "rain_washout_flag",
    "temp_humidity_index",
    # Spatial metadata
    "latitude",
    "longitude",
    "is_north_india",
    "region_code",
]

HUMAN_FEATURE_NAMES: Dict[str, str] = {
    "aqi_t": "today's AQI",
    "pm25_t": "today's PM2.5 concentration",
    "pm10_t": "today's PM10 concentration",
    "no2_t": "today's NO2 level",
    "co_t": "today's CO level",
    "so2_t": "today's SO2 level",
    "o3_t": "today's Ozone level",
    "aqi_lag_1": "yesterday's AQI",
    "aqi_lag_2": "AQI 2 days ago",
    "aqi_lag_3": "AQI 3 days ago",
    "aqi_lag_7": "AQI 7 days ago",
    "pm25_lag_1": "yesterday's PM2.5",
    "pm25_lag_2": "PM2.5 2 days ago",
    "pm25_lag_3": "PM2.5 3 days ago",
    "pm25_lag_7": "PM2.5 7 days ago",
    "aqi_roll_mean_3": "3-day average AQI",
    "aqi_roll_mean_7": "7-day average AQI",
    "aqi_roll_std_7": "7-day AQI volatility",
    "pm25_roll_mean_3": "3-day average PM2.5",
    "pm25_roll_mean_7": "7-day average PM2.5",
    "aqi_delta_1d": "24-hour AQI momentum",
    "pm25_delta_1d": "24-hour PM2.5 change",
    "month": "calendar month",
    "day_of_week": "day of week",
    "day_of_year": "day of year",
    "month_sin": "seasonal cycle (sin)",
    "month_cos": "seasonal cycle (cos)",
    "is_weekend": "weekend traffic effect",
    "season_code": "meteorological season",
    "festival_flag": "Diwali festival period",
    "crop_burning_flag": "North India stubble-burning season",
    "temperature": "ambient temperature",
    "humidity": "relative humidity",
    "wind_speed": "wind speed",
    "rainfall": "daily rainfall",
    "surface_pressure": "surface pressure",
    "low_wind_high_humidity": "low wind combined with high humidity",
    "stagnation_flag": "stagnant atmospheric inversion",
    "rain_washout_flag": "wet deposition from rainfall",
    "temp_humidity_index": "temperature-humidity coupling",
    "latitude": "city latitude",
    "longitude": "city longitude",
    "is_north_india": "Indo-Gangetic plain location",
    "region_code": "geographic region",
}

_DIWALI_TIMESTAMPS = pd.to_datetime(DIWALI_DATES)


def compute_festival_flag(dates: pd.Series) -> pd.Series:
    """Flag dates within [-2, +4] days around historical/upcoming Diwali dates."""
    dt = pd.to_datetime(dates)
    flags = np.zeros(len(dt), dtype=int)
    for d_ts in _DIWALI_TIMESTAMPS:
        diff_days = (dt - d_ts).dt.days
        flags |= ((diff_days >= -2) & (diff_days <= 4)).astype(int).to_numpy()
    return pd.Series(flags, index=dates.index)


def _season_from_month(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def _add_time_and_weather_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Compute time, festival, seasonal, and weather interaction columns."""
    out = df.copy()
    dt = pd.to_datetime(out["Date"])
    out["month"] = dt.dt.month
    out["day_of_week"] = dt.dt.dayofweek
    out["day_of_year"] = dt.dt.dayofyear
    out["month_sin"] = np.sin(2.0 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * out["month"] / 12.0)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["season"] = out["month"].apply(_season_from_month)
    out["season_code"] = out["season"].map(SEASON_MAP).fillna(0).astype(int)
    out["festival_flag"] = compute_festival_flag(dt)
    out["crop_burning_flag"] = ((out["month"].isin([10, 11])) & (out["is_north_india"] == 1)).astype(int)

    # Weather interactions: low wind combined with high humidity traps surface particulates
    out["low_wind_high_humidity"] = (out["humidity"] / 100.0) / (out["wind_speed"].clip(lower=0.0) + 1.0)
    out["stagnation_flag"] = ((out["wind_speed"] < 8.0) & (out["humidity"] > 70.0)).astype(int)
    out["rain_washout_flag"] = (out["rainfall"] >= 2.0).astype(int)
    out["temp_humidity_index"] = out["temperature"] * (out["humidity"] / 100.0)
    return out


def build_feature_dataset(save: bool = True) -> pd.DataFrame:
    """Engineer strictly causal features and t+1 / t+2 targets from cleaned_city_weather.csv."""
    clean_df = pd.read_csv(CLEANED_CSV)
    clean_df["Date"] = pd.to_datetime(clean_df["Date"])
    clean_df = clean_df.sort_values(["City", "Date"]).reset_index(drop=True)

    # Fill remaining minor secondary-gas missing values (NO2/CO/SO2/O3/PM10) using city median,
    # keeping AQI, PM2.5, and weather untouched (already clean & gap-dropped)
    for col in ["PM10", "NO2", "CO", "SO2", "O3"]:
        clean_df[col] = clean_df.groupby("City")[col].transform(lambda s: s.fillna(s.median()))
        clean_df[col] = clean_df[col].fillna(clean_df[col].median())

    engineered_parts: List[pd.DataFrame] = []
    for city, grp in clean_df.groupby("City", sort=True):
        # Reindex onto continuous daily grid so lags and shift(-1)/shift(-2) match exact calendar days!
        g = grp.set_index("Date").sort_index()
        full_idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full_idx)
        g.index.name = "Date"
        g["City"] = city

        meta = CITY_METADATA[city]
        g["latitude"] = meta["lat"]
        g["longitude"] = meta["lon"]
        g["is_north_india"] = meta["is_north_india"]
        g["region_code"] = REGION_MAP[meta["region"]]

        g["aqi_t"] = g["AQI"]
        g["pm25_t"] = g["PM2.5"]
        g["pm10_t"] = g["PM10"]
        g["no2_t"] = g["NO2"]
        g["co_t"] = g["CO"]
        g["so2_t"] = g["SO2"]
        g["o3_t"] = g["O3"]

        for lag in (1, 2, 3, 7):
            g[f"aqi_lag_{lag}"] = g["aqi_t"].shift(lag)
            g[f"pm25_lag_{lag}"] = g["pm25_t"].shift(lag)

        g["aqi_roll_mean_3"] = g["aqi_t"].rolling(3, min_periods=2).mean()
        g["aqi_roll_mean_7"] = g["aqi_t"].rolling(7, min_periods=4).mean()
        g["aqi_roll_std_7"] = g["aqi_t"].rolling(7, min_periods=4).std().fillna(0.0)
        g["pm25_roll_mean_3"] = g["pm25_t"].rolling(3, min_periods=2).mean()
        g["pm25_roll_mean_7"] = g["pm25_t"].rolling(7, min_periods=4).mean()
        g["aqi_delta_1d"] = g["aqi_t"] - g["aqi_lag_1"]
        g["pm25_delta_1d"] = g["pm25_t"] - g["pm25_lag_1"]

        # Targets built strictly with shift(-1) and shift(-2) on exact daily calendar index
        g["target_aqi_t1"] = g["aqi_t"].shift(-1)
        g["target_aqi_t2"] = g["aqi_t"].shift(-2)

        g_reset = g.reset_index()
        g_reset = _add_time_and_weather_interactions(g_reset)
        engineered_parts.append(g_reset)

    feat_df = pd.concat(engineered_parts, ignore_index=True)
    required_cols = FEATURE_COLUMNS + ["target_aqi_t1", "target_aqi_t2"]
    feat_df = feat_df.dropna(subset=required_cols).sort_values(["Date", "City"]).reset_index(drop=True)

    if save:
        FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
        feat_df.to_csv(FEATURES_CSV, index=False)
        print(f"[features] Engineered {len(feat_df)} modeling rows x {len(FEATURE_COLUMNS)} features -> {FEATURES_CSV}")
    return feat_df


def build_single_feature_row(
    city: str,
    date_str: str,
    current_pollutants: Dict[str, Optional[float]],
    current_aqi: float,
    weather_now: Dict[str, Optional[float]],
    recent_history: List[Dict[str, Any]],
    location_meta: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Construct an exact 1-row feature DataFrame for real-time /forecast & /explain inference.

    recent_history should contain prior daily records sorted oldest -> newest (at least 7 days).
    """
    meta = location_meta or CITY_METADATA.get(city) or {
        "lat": 22.0,
        "lon": 79.0,
        "is_north_india": 0,
        "region": "Central",
    }
    region_code = REGION_MAP.get(meta.get("region", "Central"), 4)
    hist_aqis = [float(r["AQI"]) for r in recent_history if r.get("AQI") is not None]
    hist_pm25 = [float(r["PM2.5"]) for r in recent_history if r.get("PM2.5") is not None]

    def _lag(arr: List[float], k: int, fallback: float) -> float:
        return float(arr[-k]) if len(arr) >= k else float(arr[0] if arr else fallback)

    pm25_now = float(current_pollutants.get("PM2.5") or _lag(hist_pm25, 1, 50.0))
    pm10_now = float(current_pollutants.get("PM10") or pm25_now * 1.6)
    no2_now = float(current_pollutants.get("NO2") or 25.0)
    co_now = float(current_pollutants.get("CO") or 0.9)
    so2_now = float(current_pollutants.get("SO2") or 10.0)
    o3_now = float(current_pollutants.get("O3") or 32.0)

    aqi_seq = (hist_aqis[-7:] + [float(current_aqi)])
    pm25_seq = (hist_pm25[-7:] + [pm25_now])

    aqi_lag_1 = _lag(hist_aqis, 1, current_aqi)
    pm25_lag_1 = _lag(hist_pm25, 1, pm25_now)

    temp = float(weather_now.get("temperature") if weather_now.get("temperature") is not None else 25.0)
    hum = float(weather_now.get("humidity") if weather_now.get("humidity") is not None else 60.0)
    wind = float(weather_now.get("wind_speed") if weather_now.get("wind_speed") is not None else 8.0)
    rain = float(weather_now.get("rainfall") if weather_now.get("rainfall") is not None else 0.0)
    pres = float(weather_now.get("surface_pressure") if weather_now.get("surface_pressure") is not None else 1012.0)

    row = pd.DataFrame([{
        "Date": pd.to_datetime(date_str),
        "City": city,
        "aqi_t": float(current_aqi),
        "pm25_t": pm25_now,
        "pm10_t": pm10_now,
        "no2_t": no2_now,
        "co_t": co_now,
        "so2_t": so2_now,
        "o3_t": o3_now,
        "aqi_lag_1": aqi_lag_1,
        "aqi_lag_2": _lag(hist_aqis, 2, aqi_lag_1),
        "aqi_lag_3": _lag(hist_aqis, 3, aqi_lag_1),
        "aqi_lag_7": _lag(hist_aqis, 7, aqi_lag_1),
        "pm25_lag_1": pm25_lag_1,
        "pm25_lag_2": _lag(hist_pm25, 2, pm25_lag_1),
        "pm25_lag_3": _lag(hist_pm25, 3, pm25_lag_1),
        "pm25_lag_7": _lag(hist_pm25, 7, pm25_lag_1),
        "aqi_roll_mean_3": float(np.mean(aqi_seq[-3:])),
        "aqi_roll_mean_7": float(np.mean(aqi_seq[-7:])),
        "aqi_roll_std_7": float(np.std(aqi_seq[-7:], ddof=1)) if len(aqi_seq) > 1 else 0.0,
        "pm25_roll_mean_3": float(np.mean(pm25_seq[-3:])),
        "pm25_roll_mean_7": float(np.mean(pm25_seq[-7:])),
        "aqi_delta_1d": float(current_aqi) - aqi_lag_1,
        "pm25_delta_1d": pm25_now - pm25_lag_1,
        "temperature": temp,
        "humidity": hum,
        "wind_speed": wind,
        "rainfall": rain,
        "surface_pressure": pres,
        "latitude": float(meta["lat"]),
        "longitude": float(meta["lon"]),
        "is_north_india": int(meta.get("is_north_india", 0)),
        "region_code": int(region_code),
    }])
    row = _add_time_and_weather_interactions(row)
    return row[FEATURE_COLUMNS]


def build_lstm_sequence_for_city(
    recent_rows_df: pd.DataFrame,
    seq_len: int = 7,
) -> np.ndarray:
    """Build (1, seq_len, n_features) tensor from >= seq_len historical feature rows."""
    tail = recent_rows_df.tail(seq_len).copy()
    if len(tail) < seq_len:
        pad_count = seq_len - len(tail)
        pad_df = pd.concat([tail.iloc[[0]]] * pad_count, ignore_index=True)
        tail = pd.concat([pad_df, tail], ignore_index=True)
    return tail[FEATURE_COLUMNS].to_numpy(dtype=np.float32)[np.newaxis, :, :]
