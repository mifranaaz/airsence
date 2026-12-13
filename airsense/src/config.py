"""Central configuration, city metadata, and constants for AirSense."""

from pathlib import Path
from typing import Dict, Any, List

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DB_PATH = BASE_DIR / "data" / "airsense.db"

INDIA_NC_PATH = DATA_RAW_DIR / "data_sfc_india_0.4deg.nc"
GLOBAL_NC_PATH = DATA_RAW_DIR / "data_sfc_global_1.2deg.nc"
CITY_DAY_CSV = DATA_RAW_DIR / "city_day.csv"
STATIONS_CSV = DATA_RAW_DIR / "stations.csv"
WEATHER_CSV = DATA_RAW_DIR / "weather_city_day.csv"
CLEANED_CSV = DATA_PROCESSED_DIR / "cleaned_city_weather.csv"
FEATURES_CSV = DATA_PROCESSED_DIR / "features_city_weather.csv"

CITY_METADATA: Dict[str, Dict[str, Any]] = {
    "Ahmedabad": {"lat": 23.0225, "lon": 72.5714, "state": "Gujarat", "region": "West", "is_north_india": 0},
    "Aizawl": {"lat": 23.7271, "lon": 92.7176, "state": "Mizoram", "region": "Northeast", "is_north_india": 0},
    "Amaravati": {"lat": 16.5062, "lon": 80.6480, "state": "Andhra Pradesh", "region": "South", "is_north_india": 0},
    "Amritsar": {"lat": 31.6340, "lon": 74.8723, "state": "Punjab", "region": "North", "is_north_india": 1},
    "Bengaluru": {"lat": 12.9716, "lon": 77.5946, "state": "Karnataka", "region": "South", "is_north_india": 0},
    "Bhopal": {"lat": 23.2599, "lon": 77.4126, "state": "Madhya Pradesh", "region": "Central", "is_north_india": 0},
    "Brajrajnagar": {"lat": 21.8447, "lon": 83.9200, "state": "Odisha", "region": "East", "is_north_india": 0},
    "Chandigarh": {"lat": 30.7333, "lon": 76.7794, "state": "Chandigarh", "region": "North", "is_north_india": 1},
    "Chennai": {"lat": 13.0827, "lon": 80.2707, "state": "Tamil Nadu", "region": "South", "is_north_india": 0},
    "Coimbatore": {"lat": 11.0168, "lon": 76.9558, "state": "Tamil Nadu", "region": "South", "is_north_india": 0},
    "Delhi": {"lat": 28.6139, "lon": 77.2090, "state": "Delhi", "region": "North", "is_north_india": 1},
    "Ernakulam": {"lat": 9.9816, "lon": 76.2999, "state": "Kerala", "region": "South", "is_north_india": 0},
    "Gurugram": {"lat": 28.4595, "lon": 77.0266, "state": "Haryana", "region": "North", "is_north_india": 1},
    "Guwahati": {"lat": 26.1445, "lon": 91.7362, "state": "Assam", "region": "Northeast", "is_north_india": 0},
    "Hyderabad": {"lat": 17.3850, "lon": 78.4867, "state": "Telangana", "region": "South", "is_north_india": 0},
    "Jaipur": {"lat": 26.9124, "lon": 75.7873, "state": "Rajasthan", "region": "North", "is_north_india": 1},
    "Jorapokhar": {"lat": 23.7021, "lon": 86.4124, "state": "Jharkhand", "region": "East", "is_north_india": 0},
    "Kochi": {"lat": 9.9312, "lon": 76.2673, "state": "Kerala", "region": "South", "is_north_india": 0},
    "Kolkata": {"lat": 22.5726, "lon": 88.3639, "state": "West Bengal", "region": "East", "is_north_india": 0},
    "Lucknow": {"lat": 26.8467, "lon": 80.9462, "state": "Uttar Pradesh", "region": "North", "is_north_india": 1},
    "Mumbai": {"lat": 19.0760, "lon": 72.8777, "state": "Maharashtra", "region": "West", "is_north_india": 0},
    "Patna": {"lat": 25.5941, "lon": 85.1376, "state": "Bihar", "region": "East", "is_north_india": 1},
    "Shillong": {"lat": 25.5788, "lon": 91.8933, "state": "Meghalaya", "region": "Northeast", "is_north_india": 0},
    "Talcher": {"lat": 20.9500, "lon": 85.2167, "state": "Odisha", "region": "East", "is_north_india": 0},
    "Thiruvananthapuram": {"lat": 8.5241, "lon": 76.9366, "state": "Kerala", "region": "South", "is_north_india": 0},
    "Visakhapatnam": {"lat": 17.6868, "lon": 83.2185, "state": "Andhra Pradesh", "region": "South", "is_north_india": 0},
}

# Exact Diwali festival dates (2015-2027) for festival_flag engineering (+/- 3 days window)
DIWALI_DATES: List[str] = [
    "2015-11-11",
    "2016-10-30",
    "2017-10-19",
    "2018-11-07",
    "2019-10-27",
    "2020-11-14",
    "2021-11-04",
    "2022-10-24",
    "2023-11-12",
    "2024-11-01",
    "2025-10-20",
    "2026-11-08",
    "2027-10-29",
]

POLLUTANT_COLUMNS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene"]
CPCB_AQI_POLLUTANTS = ["PM2.5", "PM10", "NO2", "NH3", "CO", "SO2", "O3"]
WEATHER_COLUMNS = ["temperature", "humidity", "wind_speed", "rainfall", "surface_pressure"]

CPCB_CATEGORY_META = {
    "Good": {"min": 0, "max": 50, "color": "#10b981", "impact": "Minimal impact"},
    "Satisfactory": {"min": 51, "max": 100, "color": "#84cc16", "impact": "Minor breathing discomfort to sensitive people"},
    "Moderate": {"min": 101, "max": 200, "color": "#f59e0b", "impact": "Breathing discomfort to people with lung, asthma, and heart diseases"},
    "Poor": {"min": 201, "max": 300, "color": "#f97316", "impact": "Breathing discomfort to most people on prolonged exposure"},
    "Very Poor": {"min": 301, "max": 400, "color": "#ef4444", "impact": "Respiratory illness on prolonged exposure"},
    "Severe": {"min": 401, "max": 1000, "color": "#a855f7", "impact": "Affects healthy people and seriously impacts those with existing diseases"},
}
