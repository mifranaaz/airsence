"""NetCDF reader and spatial/temporal extractor for ECMWF/CAMS surface forecast files."""

from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.io import netcdf_file

from .config import CITY_METADATA, GLOBAL_NC_PATH, INDIA_NC_PATH


def _unpack_var(var: Any) -> np.ndarray:
    """Unpack CF-1.7 packed int16 NetCDF variable to float32 in ug/m^3."""
    raw = var[:].astype(np.float32)
    scale = float(getattr(var, "scale_factor", 1.0))
    offset = float(getattr(var, "add_offset", 0.0))
    fill = getattr(var, "_FillValue", None)
    data = raw * scale + offset
    if fill is not None:
        data = np.where(raw == fill, np.nan, data)
    # kg m**-3 -> ug/m^3 (1 kg = 1e9 ug)
    return np.clip(data * 1e9, 0.0, None)


@lru_cache(maxsize=2)
def load_cams_dataset(scope: str = "india") -> Dict[str, Any]:
    """Load and cache unpacked CAMS NetCDF dataset ('india' 0.4deg or 'global' 1.2deg)."""
    path: Path = INDIA_NC_PATH if scope == "india" else GLOBAL_NC_PATH
    if not path.exists():
        raise FileNotFoundError(f"NetCDF dataset not found: {path}")

    with netcdf_file(str(path), "r", mmap=False) as nc:
        lats = nc.variables["latitude"][:].astype(np.float64)
        lons = nc.variables["longitude"][:].astype(np.float64)
        times = nc.variables["time"][:].astype(np.int64)
        forecast_hours = nc.variables["forecast_period"][:].astype(np.float64).tolist()
        pm2p5 = _unpack_var(nc.variables["pm2p5"])
        pm10 = _unpack_var(nc.variables["pm10"])
        title = getattr(nc, "title", b"").decode("utf-8", errors="ignore") if isinstance(getattr(nc, "title", b""), bytes) else str(getattr(nc, "title", ""))

    # Ensure ascending latitude & longitude ordering for clean bilinear interpolation
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        pm2p5 = pm2p5[:, ::-1, :]
        pm10 = pm10[:, ::-1, :]
    if lons[0] > lons[-1]:
        lons = lons[::-1]
        pm2p5 = pm2p5[:, :, ::-1]
        pm10 = pm10[:, :, ::-1]

    timestamps = [
        datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat() for ts in times
    ]
    return {
        "scope": scope,
        "title": title,
        "lats": lats,
        "lons": lons,
        "timestamps": timestamps,
        "forecast_hours": forecast_hours,
        "pm2p5": pm2p5,
        "pm10": pm10,
    }


def _bilinear_sample(grid: np.ndarray, lats: np.ndarray, lons: np.ndarray, lat: float, lon: float) -> float:
    """Bilinearly interpolate a 2D (lat, lon) field at (lat, lon)."""
    if lon < 0 and lons.min() >= 0:
        lon = lon % 360.0
    lat_c = float(np.clip(lat, lats[0], lats[-1]))
    lon_c = float(np.clip(lon, lons[0], lons[-1]))

    i1 = int(np.searchsorted(lats, lat_c, side="right"))
    i0 = max(0, i1 - 1)
    i1 = min(len(lats) - 1, i1)

    j1 = int(np.searchsorted(lons, lon_c, side="right"))
    j0 = max(0, j1 - 1)
    j1 = min(len(lons) - 1, j1)

    wy = 0.0 if i1 == i0 else (lat_c - lats[i0]) / (lats[i1] - lats[i0])
    wx = 0.0 if j1 == j0 else (lon_c - lons[j0]) / (lons[j1] - lons[j0])

    v00 = float(grid[i0, j0])
    v01 = float(grid[i0, j1])
    v10 = float(grid[i1, j0])
    v11 = float(grid[i1, j1])

    return (
        v00 * (1 - wy) * (1 - wx)
        + v01 * (1 - wy) * wx
        + v10 * wy * (1 - wx)
        + v11 * wy * wx
    )


def is_inside_india_grid(lat: float, lon: float) -> bool:
    """Return True if coordinates fall inside the 0.4deg India CAMS NetCDF domain."""
    return 4.4 <= lat <= 39.9 and 66.4 <= lon <= 99.6


def get_coords_cams_series(lat: float, lon: float, scope: Optional[str] = None) -> List[Dict[str, Any]]:
    """Extract 0h..48h (6-hour step) CAMS PM2.5 and PM10 forecast for arbitrary (lat, lon)."""
    resolved_scope = scope or ("india" if is_inside_india_grid(lat, lon) else "global")
    ds = load_cams_dataset(resolved_scope)
    series: List[Dict[str, Any]] = []
    for idx, hour in enumerate(ds["forecast_hours"]):
        pm25_val = _bilinear_sample(ds["pm2p5"][idx], ds["lats"], ds["lons"], lat, lon)
        pm10_val = _bilinear_sample(ds["pm10"][idx], ds["lats"], ds["lons"], lat, lon)
        series.append({
            "step_index": idx,
            "forecast_hour": float(hour),
            "timestamp_utc": ds["timestamps"][idx],
            "pm25_ug_m3": round(float(pm25_val), 2),
            "pm10_ug_m3": round(float(pm10_val), 2),
            "cams_scope": resolved_scope,
        })
    return series


def get_city_cams_series(city: str, scope: str = "india") -> List[Dict[str, Any]]:
    """Extract 0h..48h (6-hour step) CAMS PM2.5 and PM10 forecast for a city."""
    meta = CITY_METADATA.get(city)
    if meta is None:
        raise KeyError(f"Unknown city: {city}")
    return get_coords_cams_series(meta["lat"], meta["lon"], scope=scope)


def get_cams_grid_payload(
    scope: str = "india",
    step_index: int = 0,
    stride: Optional[int] = None,
) -> Dict[str, Any]:
    """Return spatial grid points (lat, lon, pm25, pm10) for 3D WebGL visualization."""
    ds = load_cams_dataset(scope)
    n_steps = len(ds["forecast_hours"])
    step = int(np.clip(step_index, 0, n_steps - 1))
    if stride is None:
        stride = 1 if scope == "india" else 2

    lats = ds["lats"][::stride]
    lons = ds["lons"][::stride]
    pm25_slice = ds["pm2p5"][step, ::stride, ::stride]
    pm10_slice = ds["pm10"][step, ::stride, ::stride]

    points: List[Dict[str, float]] = []
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            v25 = float(pm25_slice[i, j])
            v10 = float(pm10_slice[i, j])
            # Convert 0..360 longitude to -180..180 for 3D Earth mapping
            norm_lon = float(lon - 360.0 if lon > 180.0 else lon)
            points.append({
                "lat": round(float(lat), 2),
                "lon": round(norm_lon, 2),
                "pm25": round(v25, 2),
                "pm10": round(v10, 2),
            })

    return {
        "scope": scope,
        "title": ds["title"],
        "step_index": step,
        "forecast_hour": ds["forecast_hours"][step],
        "timestamp_utc": ds["timestamps"][step],
        "available_steps": [
            {"step_index": k, "forecast_hour": ds["forecast_hours"][k], "timestamp_utc": ds["timestamps"][k]}
            for k in range(n_steps)
        ],
        "stats": {
            "pm25_min": round(float(np.nanmin(pm25_slice)), 2),
            "pm25_mean": round(float(np.nanmean(pm25_slice)), 2),
            "pm25_max": round(float(np.nanmax(pm25_slice)), 2),
            "pm10_max": round(float(np.nanmax(pm10_slice)), 2),
        },
        "points": points,
    }
