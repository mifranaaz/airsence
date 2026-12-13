"""Step 3 & 4: Exploratory Data Analysis, CPCB AQI validation, outlier capping, and gap handling."""

import json
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .aqi import add_computed_aqi_columns, assign_aqi_category, validate_against_dataset
from .config import (
    CITY_DAY_CSV,
    CITY_METADATA,
    CLEANED_CSV,
    FIGURES_DIR,
    POLLUTANT_COLUMNS,
    REPORTS_DIR,
    WEATHER_COLUMNS,
    WEATHER_CSV,
)

# Physical / domain sanity upper caps to suppress malfunctioning sensor readings (e.g. Ahmedabad CO=175.8, AQI=2049)
UPPER_CAPS: Dict[str, float] = {
    "PM2.5": 650.0,
    "PM10": 900.0,
    "NO": 300.0,
    "NO2": 300.0,
    "NOx": 400.0,
    "NH3": 300.0,
    "CO": 35.0,
    "SO2": 200.0,
    "O3": 250.0,
    "Benzene": 100.0,
    "Toluene": 150.0,
    "Xylene": 80.0,
    "AQI": 650.0,
}


def get_season(month: int) -> str:
    """Map calendar month (1-12) to Indian meteorological season."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def _save_eda_plots(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    """Generate clean publication-ready EDA figures in reports/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")

    # 1. Missing values per column & top missing cities
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    col_miss = (raw_df.isna().mean() * 100).drop(["City", "Date"]).sort_values()
    axes[0].barh(col_miss.index, col_miss.values, color="#38bdf8")
    axes[0].set_title("Missing Values by Column (Raw city_day.csv)")
    axes[0].set_xlabel("Missing (%)")
    axes[0].grid(axis="x", alpha=0.2)

    city_miss = (raw_df.groupby("City")["AQI"].apply(lambda s: s.isna().mean() * 100)).sort_values()
    axes[1].barh(city_miss.index, city_miss.values, color="#f97316")
    axes[1].set_title("AQI Missingness by City (%)")
    axes[1].set_xlabel("Missing AQI (%)")
    axes[1].grid(axis="x", alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_missingness.png", dpi=150)
    plt.close(fig)

    # 2. AQI over time across representative Indian cities
    focus_cities = ["Delhi", "Ahmedabad", "Patna", "Mumbai", "Bengaluru", "Chennai"]
    fig, ax = plt.subplots(figsize=(14, 5.5))
    for c in focus_cities:
        sub = clean_df[clean_df["City"] == c].sort_values("Date")
        rolled = sub.set_index("Date")["AQI"].rolling("30D", min_periods=7).mean()
        ax.plot(rolled.index, rolled.values, label=c, linewidth=1.8, alpha=0.9)
    ax.set_title("30-Day Rolling AQI Across Representative Indian Cities (2015–2020)")
    ax.set_ylabel("CPCB AQI")
    ax.set_xlabel("Date")
    ax.legend(ncol=3, frameon=False)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_aqi_timeseries.png", dpi=150)
    plt.close(fig)

    # 3. Seasonality: North India vs Other Regions monthly profile
    fig, ax = plt.subplots(figsize=(11, 5))
    tmp = clean_df.copy()
    tmp["month"] = tmp["Date"].dt.month
    tmp["RegionGroup"] = np.where(tmp["is_north_india"] == 1, "North / Indo-Gangetic Belt", "South / West / Coastal & NE")
    monthly = tmp.groupby(["RegionGroup", "month"])["AQI"].agg(["mean", "median"]).reset_index()
    for grp, color in [("North / Indo-Gangetic Belt", "#ef4444"), ("South / West / Coastal & NE", "#10b981")]:
        g = monthly[monthly["RegionGroup"] == grp]
        ax.plot(g["month"], g["mean"], marker="o", linewidth=2.4, label=f"{grp} (Mean)", color=color)
        ax.plot(g["month"], g["median"], linestyle="--", linewidth=1.5, alpha=0.75, label=f"{grp} (Median)", color=color)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_title("Seasonality Analysis: Winter & Post-Monsoon Peaks in North India")
    ax.set_ylabel("AQI")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_seasonality_north_vs_south.png", dpi=150)
    plt.close(fig)

    # 4. Correlation matrix (pollutants + weather + AQI)
    corr_cols = ["AQI", "PM2.5", "PM10", "NO2", "CO", "SO2", "O3", "temperature", "humidity", "wind_speed", "rainfall"]
    corr = clean_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_cols)))
    ax.set_yticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=45, ha="right")
    ax.set_yticklabels(corr_cols)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Pollutant & Meteorological Correlation Matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_correlations.png", dpi=150)
    plt.close(fig)

    # 5. CPCB computed AQI vs Dataset AQI validation scatter
    val_df = clean_df.dropna(subset=["AQI", "computed_aqi"]).sample(min(5000, len(clean_df)), random_state=42)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(val_df["computed_aqi"], val_df["AQI"], alpha=0.28, s=14, color="#38bdf8")
    lim = max(val_df["computed_aqi"].max(), val_df["AQI"].max(), 500)
    ax.plot([0, lim], [0, lim], "--", color="#f59e0b", linewidth=1.8, label="1:1 Reference")
    ax.set_xlabel("Computed CPCB AQI (from pollutant sub-indices)")
    ax.set_ylabel("Dataset Reported AQI (cleaned)")
    ax.set_title("CPCB AQI Engine Validation vs Dataset AQI")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_cpcb_validation.png", dpi=150)
    plt.close(fig)


def run_eda_and_cleaning() -> Dict[str, Any]:
    """Execute full Step 3 cleaning & Step 4 CPCB validation pipeline."""
    raw_df = pd.read_csv(CITY_DAY_CSV)
    weather_df = pd.read_csv(WEATHER_CSV)

    raw_df["Date"] = pd.to_datetime(raw_df["Date"])
    weather_df["Date"] = pd.to_datetime(weather_df["Date"])
    weather_df = weather_df.drop_duplicates(subset=["City", "Date"])

    # Raw diagnostics before cleaning
    raw_missing_cols = {
        col: round(float(raw_df[col].isna().mean() * 100), 2)
        for col in raw_df.columns if col not in ("City", "Date")
    }
    raw_missing_city = {
        city: round(float(grp["AQI"].isna().mean() * 100), 2)
        for city, grp in raw_df.groupby("City")
    }
    raw_cpcb_validation = validate_against_dataset(raw_df)
    outliers_above_650 = int((raw_df["AQI"] > 650).sum())
    negative_pollutant_counts = {
        col: int((raw_df[col] < 0).sum()) for col in POLLUTANT_COLUMNS if col in raw_df.columns
    }

    # Step 3a: Merge weather and cap impossible values before time interpolation
    merged = raw_df.merge(weather_df, on=["City", "Date"], how="left")
    merged["City"] = merged["City"].astype(str)
    merged = merged.sort_values(["City", "Date"]).reset_index(drop=True)

    capped_counts: Dict[str, int] = {}
    for col, cap_val in UPPER_CAPS.items():
        if col in merged.columns:
            neg_mask = merged[col] < 0
            merged.loc[neg_mask, col] = 0.0
            over_mask = merged[col] > cap_val
            capped_counts[col] = int(over_mask.sum())
            merged.loc[over_mask, col] = cap_val

    # Step 3b: Time-based interpolation up to 3 days per city; drop longer gaps
    numeric_interp_cols = [c for c in POLLUTANT_COLUMNS + ["AQI"] + WEATHER_COLUMNS + ["wind_direction"] if c in merged.columns]
    city_frames: List[pd.DataFrame] = []
    rows_before_gap_drop = 0
    rows_dropped_long_gaps = 0

    for city, grp in merged.groupby("City", sort=True):
        g = grp.drop_duplicates(subset=["Date"]).set_index("Date").sort_index()
        full_idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(full_idx)
        g["City"] = city
        g.index.name = "Date"
        rows_before_gap_drop += len(g)

        # Track whether row existed with real AQI before interpolation
        g["is_interpolated_aqi"] = g["AQI"].isna().astype(int)
        g[numeric_interp_cols] = g[numeric_interp_cols].interpolate(
            method="time", limit=3, limit_area="inside"
        )

        # Recompute CPCB AQI on interpolated/cleaned pollutants
        g_reset = g.reset_index()
        g_reset = add_computed_aqi_columns(g_reset, strict_cpcb=False)

        # Where AQI is still missing after <=3-day gap interpolation, fill ONLY if gap<=3 and computed_aqi exists;
        # Wait: if AQI was missing >3 consecutive days AND PM2.5/PM10 were also missing >3 days, both are NaN -> dropped!
        still_missing_mask = g_reset["AQI"].isna() | g_reset["PM2.5"].isna() | g_reset["temperature"].isna()
        rows_dropped_long_gaps += int(still_missing_mask.sum())
        clean_city = g_reset.loc[~still_missing_mask].copy()

        # Ensure AQI_Bucket is consistent with cleaned/capped AQI
        clean_city["AQI_Bucket"] = clean_city["AQI"].apply(assign_aqi_category)
        meta = CITY_METADATA[city]
        clean_city["state"] = meta["state"]
        clean_city["region"] = meta["region"]
        clean_city["latitude"] = meta["lat"]
        clean_city["longitude"] = meta["lon"]
        clean_city["is_north_india"] = meta["is_north_india"]
        clean_city["season"] = clean_city["Date"].dt.month.apply(get_season)
        city_frames.append(clean_city)

    clean_df = pd.concat(city_frames, ignore_index=True)
    clean_df = clean_df.sort_values(["City", "Date"]).reset_index(drop=True)

    # Post-cleaning CPCB validation
    clean_cpcb_validation = validate_against_dataset(clean_df)

    # Seasonal & regional summary
    seasonal_summary = (
        clean_df.groupby(["is_north_india", "season"])["AQI"]
        .agg(["count", "mean", "median", "std"])
        .round(2)
        .reset_index()
        .to_dict("records")
    )

    corr_cols = ["AQI", "PM2.5", "PM10", "NO2", "CO", "SO2", "O3", "temperature", "humidity", "wind_speed", "rainfall"]
    corr_matrix = clean_df[corr_cols].corr().round(3).to_dict()

    CLEANED_CSV.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEANED_CSV, index=False)
    _save_eda_plots(raw_df, clean_df)

    summary = {
        "raw_rows": int(len(raw_df)),
        "raw_cities": int(raw_df["City"].nunique()),
        "date_min": str(raw_df["Date"].min().date()),
        "date_max": str(raw_df["Date"].max().date()),
        "cleaned_rows": int(len(clean_df)),
        "cleaned_cities": int(clean_df["City"].nunique()),
        "interpolated_aqi_rows_kept": int(clean_df["is_interpolated_aqi"].sum()),
        "rows_dropped_long_gaps": rows_dropped_long_gaps,
        "outliers_above_650_aqi": outliers_above_650,
        "capped_counts": capped_counts,
        "negative_pollutant_counts": negative_pollutant_counts,
        "raw_missing_per_column_pct": raw_missing_cols,
        "raw_missing_aqi_per_city_pct": raw_missing_city,
        "cpcb_validation_raw": raw_cpcb_validation,
        "cpcb_validation_cleaned": clean_cpcb_validation,
        "seasonal_summary": seasonal_summary,
        "correlations_with_aqi": corr_matrix["AQI"],
        "correlation_matrix": corr_matrix,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[eda_clean] Saved cleaned dataset ({len(clean_df)} rows) to {CLEANED_CSV}")
    print(f"[eda_clean] Interpolated short gaps (<=3d): {summary['interpolated_aqi_rows_kept']}, dropped long gaps: {rows_dropped_long_gaps}")
    print(f"[eda_clean] CPCB validation Pearson r (cleaned <=500): {clean_cpcb_validation['pearson_r_le_500']}")
    return summary


if __name__ == "__main__":
    run_eda_and_cleaning()
