"""SQLite database integration for AirSense historical series, stations, predictions, and user feedback."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Generator, List, Optional

import pandas as pd

from .config import CITY_METADATA, CLEANED_CSV, DB_PATH, STATIONS_CSV


@contextmanager
def get_conn() -> Generator[sqlite3.Connection, None, None]:
    """Yield a sqlite3 connection with row factory and WAL mode."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(seed_if_empty: bool = True) -> None:
    """Create schema tables and seed cities, stations, and cleaned daily AQ+weather records."""
    with get_conn() as conn:
        cur = conn.cursor()
        cur.executescript(
            """
            PRAGMA journal_mode=WAL;

            CREATE TABLE IF NOT EXISTS cities (
                city TEXT PRIMARY KEY,
                state TEXT NOT NULL,
                region TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                is_north_india INTEGER NOT NULL,
                station_count INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS stations (
                station_id TEXT PRIMARY KEY,
                station_name TEXT,
                city TEXT,
                state TEXT,
                status TEXT
            );

            CREATE TABLE IF NOT EXISTS air_quality_daily (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                city TEXT NOT NULL,
                date TEXT NOT NULL,
                pm25 REAL,
                pm10 REAL,
                no2 REAL,
                nh3 REAL,
                co REAL,
                so2 REAL,
                o3 REAL,
                aqi REAL,
                computed_aqi REAL,
                aqi_bucket TEXT,
                dominant_pollutant TEXT,
                temperature REAL,
                humidity REAL,
                wind_speed REAL,
                rainfall REAL,
                surface_pressure REAL,
                season TEXT,
                UNIQUE(city, date)
            );
            CREATE INDEX IF NOT EXISTS idx_aq_city_date ON air_quality_daily(city, date);

            CREATE TABLE IF NOT EXISTS forecast_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                city TEXT NOT NULL,
                model_name TEXT NOT NULL,
                current_aqi REAL,
                pred_t1 REAL NOT NULL,
                pred_t2 REAL NOT NULL,
                source_mode TEXT,
                explanation_text TEXT
            );

            CREATE TABLE IF NOT EXISTS user_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                city TEXT,
                profile TEXT,
                usefulness_rating INTEGER NOT NULL,
                clarity_rating INTEGER NOT NULL,
                trust_rating INTEGER NOT NULL,
                would_use_daily TEXT NOT NULL,
                comments TEXT
            );
            """
        )

    if seed_if_empty:
        seed_database()


def seed_database(force: bool = False) -> None:
    """Populate cities, stations, and cleaned historical daily observations from CSVs."""
    with get_conn() as conn:
        city_count = conn.execute("SELECT COUNT(*) FROM cities").fetchone()[0]
        aq_count = conn.execute("SELECT COUNT(*) FROM air_quality_daily").fetchone()[0]

    if not force and city_count >= len(CITY_METADATA) and aq_count > 0:
        return

    stations_df = pd.read_csv(STATIONS_CSV)
    station_counts = stations_df.groupby("City")["StationId"].count().to_dict()

    with get_conn() as conn:
        if force:
            conn.execute("DELETE FROM cities")
            conn.execute("DELETE FROM stations")
            conn.execute("DELETE FROM air_quality_daily")

        city_rows = [
            (
                city,
                meta["state"],
                meta["region"],
                meta["lat"],
                meta["lon"],
                meta["is_north_india"],
                int(station_counts.get(city, 1)),
            )
            for city, meta in CITY_METADATA.items()
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO cities (city, state, region, latitude, longitude, is_north_india, station_count)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            city_rows,
        )

        st_rows = [
            (
                str(r["StationId"]),
                str(r["StationName"]),
                str(r["City"]),
                str(r["State"]),
                str(r["Status"]) if pd.notna(r["Status"]) else "Unknown",
            )
            for _, r in stations_df.iterrows()
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO stations (station_id, station_name, city, state, status)
            VALUES (?, ?, ?, ?, ?)
            """,
            st_rows,
        )

        if CLEANED_CSV.exists():
            clean_df = pd.read_csv(CLEANED_CSV)
            clean_df["Date"] = pd.to_datetime(clean_df["Date"]).dt.strftime("%Y-%m-%d")
            records = []
            for _, r in clean_df.iterrows():
                records.append((
                    r["City"],
                    r["Date"],
                    None if pd.isna(r["PM2.5"]) else float(r["PM2.5"]),
                    None if pd.isna(r["PM10"]) else float(r["PM10"]),
                    None if pd.isna(r["NO2"]) else float(r["NO2"]),
                    None if pd.isna(r["NH3"]) else float(r["NH3"]),
                    None if pd.isna(r["CO"]) else float(r["CO"]),
                    None if pd.isna(r["SO2"]) else float(r["SO2"]),
                    None if pd.isna(r["O3"]) else float(r["O3"]),
                    None if pd.isna(r["AQI"]) else float(r["AQI"]),
                    None if pd.isna(r["computed_aqi"]) else float(r["computed_aqi"]),
                    None if pd.isna(r["AQI_Bucket"]) else str(r["AQI_Bucket"]),
                    None if pd.isna(r["dominant_pollutant"]) else str(r["dominant_pollutant"]),
                    None if pd.isna(r["temperature"]) else float(r["temperature"]),
                    None if pd.isna(r["humidity"]) else float(r["humidity"]),
                    None if pd.isna(r["wind_speed"]) else float(r["wind_speed"]),
                    None if pd.isna(r["rainfall"]) else float(r["rainfall"]),
                    None if pd.isna(r["surface_pressure"]) else float(r["surface_pressure"]),
                    None if pd.isna(r["season"]) else str(r["season"]),
                ))
            conn.executemany(
                """
                INSERT OR REPLACE INTO air_quality_daily (
                    city, date, pm25, pm10, no2, nh3, co, so2, o3, aqi, computed_aqi,
                    aqi_bucket, dominant_pollutant, temperature, humidity, wind_speed,
                    rainfall, surface_pressure, season
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )


def get_all_cities_summary() -> List[Dict[str, Any]]:
    """Return all 26 cities with latest recorded AQI, weather, coordinates, and stations."""
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT c.*, d.date AS latest_date, d.aqi AS latest_aqi, d.computed_aqi AS latest_computed_aqi,
                   d.aqi_bucket AS latest_bucket, d.dominant_pollutant, d.pm25, d.pm10,
                   d.temperature, d.humidity, d.wind_speed, d.rainfall
            FROM cities c
            LEFT JOIN air_quality_daily d
              ON d.city = c.city
             AND d.date = (SELECT MAX(date) FROM air_quality_daily WHERE city = c.city)
            ORDER BY c.city ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_city_recent_history(city: str, days: int = 30) -> List[Dict[str, Any]]:
    """Return latest N daily rows for a city ordered chronologically (oldest -> newest)."""
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT date AS Date, pm25 AS "PM2.5", pm10 AS "PM10", no2 AS "NO2", nh3 AS "NH3",
                   co AS "CO", so2 AS "SO2", o3 AS "O3", aqi AS "AQI", computed_aqi,
                   aqi_bucket, dominant_pollutant, temperature, humidity, wind_speed,
                   rainfall, surface_pressure, season
            FROM air_quality_daily
            WHERE city = ?
            ORDER BY date DESC
            LIMIT ?
            """,
            (city, int(days)),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def get_city_stations(city: str) -> List[Dict[str, Any]]:
    """Return monitoring stations registered for a city."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM stations WHERE city = ? ORDER BY station_id",
            (city,),
        ).fetchall()
    return [dict(r) for r in rows]


def log_forecast(
    city: str,
    model_name: str,
    current_aqi: float,
    pred_t1: float,
    pred_t2: float,
    source_mode: str,
    explanation_text: str,
) -> None:
    """Persist forecast run to SQLite forecast_logs."""
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO forecast_logs (created_at, city, model_name, current_aqi, pred_t1, pred_t2, source_mode, explanation_text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                city,
                model_name,
                float(current_aqi),
                float(pred_t1),
                float(pred_t2),
                source_mode,
                explanation_text,
            ),
        )


def get_recent_forecast_logs(limit: int = 12) -> List[Dict[str, Any]]:
    """Fetch recent forecast logs for auditability."""
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM forecast_logs ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(r) for r in rows]


def save_feedback(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Save a user feedback survey response to SQLite."""
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO user_feedback (
                created_at, city, profile, usefulness_rating, clarity_rating, trust_rating, would_use_daily, comments
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                payload.get("city"),
                payload.get("profile", "general"),
                int(payload["usefulness_rating"]),
                int(payload["clarity_rating"]),
                int(payload["trust_rating"]),
                str(payload["would_use_daily"]),
                str(payload.get("comments", "")).strip(),
            ),
        )
        new_id = cur.lastrowid
    return {"id": new_id, "created_at": now, **payload}


def get_feedback_summary() -> Dict[str, Any]:
    """Return aggregate survey statistics and recent feedback entries."""
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM user_feedback ORDER BY id DESC LIMIT 50").fetchall()
        stats = conn.execute(
            """
            SELECT COUNT(*) AS count,
                   ROUND(AVG(usefulness_rating), 2) AS avg_usefulness,
                   ROUND(AVG(clarity_rating), 2) AS avg_clarity,
                   ROUND(AVG(trust_rating), 2) AS avg_trust
            FROM user_feedback
            """
        ).fetchone()
    return {
        "stats": dict(stats) if stats else {"count": 0, "avg_usefulness": None, "avg_clarity": None, "avg_trust": None},
        "entries": [dict(r) for r in rows],
    }
