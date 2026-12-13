"""CPCB National Air Quality Index (NAQI) calculation and validation engine."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import CPCB_AQI_POLLUTANTS, CPCB_CATEGORY_META

# Official CPCB breakpoint segments: (BP_Lo, BP_Hi, I_Lo, I_Hi)
# Continuous breakpoints for piecewise linear interpolation + final open-ended segment slope
CPCB_BREAKPOINTS: Dict[str, List[Tuple[float, float, float, float]]] = {
    "PM2.5": [
        (0.0, 30.0, 0.0, 50.0),
        (30.0, 60.0, 50.0, 100.0),
        (60.0, 90.0, 100.0, 200.0),
        (90.0, 120.0, 200.0, 300.0),
        (120.0, 250.0, 300.0, 400.0),
        (250.0, 380.0, 400.0, 500.0),
    ],
    "PM10": [
        (0.0, 50.0, 0.0, 50.0),
        (50.0, 100.0, 50.0, 100.0),
        (100.0, 250.0, 100.0, 200.0),
        (250.0, 350.0, 200.0, 300.0),
        (350.0, 430.0, 300.0, 400.0),
        (430.0, 510.0, 400.0, 500.0),
    ],
    "NO2": [
        (0.0, 40.0, 0.0, 50.0),
        (40.0, 80.0, 50.0, 100.0),
        (80.0, 180.0, 100.0, 200.0),
        (180.0, 280.0, 200.0, 300.0),
        (280.0, 400.0, 300.0, 400.0),
        (400.0, 520.0, 400.0, 500.0),
    ],
    "O3": [
        (0.0, 50.0, 0.0, 50.0),
        (50.0, 100.0, 50.0, 100.0),
        (100.0, 168.0, 100.0, 200.0),
        (168.0, 208.0, 200.0, 300.0),
        (208.0, 748.0, 300.0, 400.0),
        (748.0, 948.0, 400.0, 500.0),
    ],
    "CO": [
        (0.0, 1.0, 0.0, 50.0),
        (1.0, 2.0, 50.0, 100.0),
        (2.0, 10.0, 100.0, 200.0),
        (10.0, 17.0, 200.0, 300.0),
        (17.0, 34.0, 300.0, 400.0),
        (34.0, 51.0, 400.0, 500.0),
    ],
    "SO2": [
        (0.0, 40.0, 0.0, 50.0),
        (40.0, 80.0, 50.0, 100.0),
        (80.0, 380.0, 100.0, 200.0),
        (380.0, 800.0, 200.0, 300.0),
        (800.0, 1600.0, 300.0, 400.0),
        (1600.0, 2400.0, 400.0, 500.0),
    ],
    "NH3": [
        (0.0, 200.0, 0.0, 50.0),
        (200.0, 400.0, 50.0, 100.0),
        (400.0, 800.0, 100.0, 200.0),
        (800.0, 1200.0, 200.0, 300.0),
        (1200.0, 1800.0, 300.0, 400.0),
        (1800.0, 2400.0, 400.0, 500.0),
    ],
}


def compute_sub_index(pollutant: str, concentration: Optional[float]) -> Optional[float]:
    """Compute CPCB sub-index for a single pollutant concentration."""
    if concentration is None or pd.isna(concentration):
        return None
    val = float(concentration)
    if val < 0:
        return None
    table = CPCB_BREAKPOINTS.get(pollutant)
    if table is None:
        return None

    for bp_lo, bp_hi, i_lo, i_hi in table:
        if val <= bp_hi:
            sub = ((i_hi - i_lo) / (bp_hi - bp_lo)) * (val - bp_lo) + i_lo
            return round(float(sub), 2)

    # Above 500 breakpoint: extrapolate linearly along the Severe slope
    bp_lo, bp_hi, i_lo, i_hi = table[-1]
    sub = ((i_hi - i_lo) / (bp_hi - bp_lo)) * (val - bp_lo) + i_lo
    return round(float(sub), 2)


def assign_aqi_category(aqi_value: Optional[float]) -> Optional[str]:
    """Map numeric AQI to official CPCB category."""
    if aqi_value is None or pd.isna(aqi_value):
        return None
    val = float(aqi_value)
    if val <= 50:
        return "Good"
    if val <= 100:
        return "Satisfactory"
    if val <= 200:
        return "Moderate"
    if val <= 300:
        return "Poor"
    if val <= 400:
        return "Very Poor"
    return "Severe"


def compute_cpcb_aqi(
    pollutants: Dict[str, Optional[float]],
    strict_cpcb: bool = False,
    cap_500: bool = False,
) -> Dict[str, Any]:
    """Compute sub-indices, overall AQI (max), dominant pollutant, and category."""
    sub_indices: Dict[str, Optional[float]] = {}
    valid_subs: Dict[str, float] = {}

    for pol in CPCB_AQI_POLLUTANTS:
        sub = compute_sub_index(pol, pollutants.get(pol))
        sub_indices[pol] = sub
        if sub is not None:
            valid_subs[pol] = sub

    has_pm = ("PM2.5" in valid_subs) or ("PM10" in valid_subs)
    cpcb_criteria_met = has_pm and len(valid_subs) >= 3

    if not valid_subs or (strict_cpcb and not cpcb_criteria_met):
        return {
            "aqi": None,
            "category": None,
            "color": "#64748b",
            "impact": "Insufficient pollutant readings",
            "dominant_pollutant": None,
            "sub_indices": sub_indices,
            "valid_pollutant_count": len(valid_subs),
            "cpcb_criteria_met": cpcb_criteria_met,
        }

    dominant_pollutant = max(valid_subs, key=lambda k: valid_subs[k])
    raw_aqi = valid_subs[dominant_pollutant]
    final_aqi = min(raw_aqi, 500.0) if cap_500 else raw_aqi
    final_aqi = float(round(final_aqi))
    category = assign_aqi_category(final_aqi)
    meta = CPCB_CATEGORY_META[category]  # type: ignore[index]

    return {
        "aqi": final_aqi,
        "category": category,
        "color": meta["color"],
        "impact": meta["impact"],
        "dominant_pollutant": dominant_pollutant,
        "sub_indices": sub_indices,
        "valid_pollutant_count": len(valid_subs),
        "cpcb_criteria_met": cpcb_criteria_met,
    }


def add_computed_aqi_columns(df: pd.DataFrame, strict_cpcb: bool = True) -> pd.DataFrame:
    """Vectorized/row-wise enrichment adding computed_aqi, computed_category, dominant_pollutant."""
    out = df.copy()
    for pol in CPCB_AQI_POLLUTANTS:
        col_name = f"sub_{pol}"
        if pol in out.columns:
            out[col_name] = pd.to_numeric(
                out[pol].apply(lambda v, p=pol: compute_sub_index(p, v)),
                errors="coerce",
            )
        else:
            out[col_name] = np.nan

    sub_cols = [f"sub_{pol}" for pol in CPCB_AQI_POLLUTANTS]
    sub_matrix = out[sub_cols].astype(float)
    valid_counts = sub_matrix.notna().sum(axis=1)
    has_pm = out["sub_PM2.5"].notna() | out["sub_PM10"].notna()

    max_vals = sub_matrix.max(axis=1).to_numpy(dtype=float)
    dom_cols = sub_matrix.fillna(-1.0).idxmax(axis=1).str.replace("sub_", "", regex=False)

    if strict_cpcb:
        valid_mask = has_pm & (valid_counts >= 3)
    else:
        valid_mask = valid_counts >= 1

    out["computed_aqi"] = np.where(valid_mask, np.round(max_vals), np.nan)
    out["computed_category"] = out["computed_aqi"].apply(assign_aqi_category)
    out["dominant_pollutant"] = np.where(valid_mask, dom_cols, None)
    return out


def validate_against_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate CPCB AQI engine against dataset's existing AQI and AQI_Bucket columns."""
    enriched = add_computed_aqi_columns(df, strict_cpcb=True)
    both = enriched.dropna(subset=["AQI", "computed_aqi"]).copy()
    both["Date"] = both["Date"].astype(str)
    both["abs_err"] = (both["AQI"] - both["computed_aqi"]).abs()

    # Also evaluate within CPCB standard range (<= 500) where sensor artifacts are excluded
    within_500 = both[both["AQI"] <= 500]
    bucket_match = (both["AQI_Bucket"] == both["computed_category"]).mean() * 100.0
    bucket_match_500 = (within_500["AQI_Bucket"] == within_500["computed_category"]).mean() * 100.0

    corr = float(both["AQI"].corr(both["computed_aqi"]))
    corr_500 = float(within_500["AQI"].corr(within_500["computed_aqi"]))

    return {
        "rows_with_both": int(len(both)),
        "mae_all": round(float(both["abs_err"].mean()), 2),
        "rmse_all": round(float(np.sqrt(((both["AQI"] - both["computed_aqi"]) ** 2).mean())), 2),
        "median_abs_err": round(float(both["abs_err"].median()), 2),
        "pearson_r_all": round(corr, 4),
        "bucket_exact_match_pct": round(float(bucket_match), 2),
        "rows_aqi_le_500": int(len(within_500)),
        "mae_le_500": round(float(within_500["abs_err"].mean()), 2),
        "pearson_r_le_500": round(corr_500, 4),
        "bucket_match_le_500_pct": round(float(bucket_match_500), 2),
        "large_discrepancy_sample": both.sort_values("abs_err", ascending=False)[
            ["City", "Date", "AQI", "computed_aqi", "AQI_Bucket", "computed_category", "dominant_pollutant"]
        ].head(5).to_dict("records"),
    }
