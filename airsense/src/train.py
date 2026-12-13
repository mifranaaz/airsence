"""Step 6: Chronological ML training, TimeSeriesSplit tuning, LSTM training, and evaluation."""

import json
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .aqi import assign_aqi_category
from .config import FEATURES_CSV, FIGURES_DIR, MODELS_DIR
from .explain import generate_global_shap_artifacts
from .features import FEATURE_COLUMNS, build_feature_dataset
from .lstm_numpy import SequenceLSTMRegressor

SEED = 42
np.random.seed(SEED)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression + CPCB bucket agreement metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, 750.0)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.var(y_true) > 0 else 0.0
    mape = float(np.mean(np.abs(y_true - y_pred) / np.maximum(y_true, 1.0)) * 100.0)

    true_b = [assign_aqi_category(v) for v in y_true]
    pred_b = [assign_aqi_category(v) for v in y_pred]
    bucket_acc = float(np.mean([a == b for a, b in zip(true_b, pred_b)]) * 100.0)
    return {
        "n": int(len(y_true)),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
        "bucket_acc_pct": round(bucket_acc, 2),
    }


def _build_lstm_sequences(
    df: pd.DataFrame,
    target_col: str,
    seq_len: int = 7,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build contiguous daily (N, seq_len, F) sequences per city without crossing date gaps."""
    df_sorted = df.sort_values(["City", "Date"]).copy()
    df_sorted["Date"] = pd.to_datetime(df_sorted["Date"])

    seqs: List[np.ndarray] = []
    targets: List[float] = []
    meta_rows: List[Dict[str, Any]] = []

    for city, grp in df_sorted.groupby("City", sort=True):
        grp = grp.reset_index(drop=True)
        dates = grp["Date"].to_numpy()
        X_vals = grp[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        y_vals = grp[target_col].to_numpy(dtype=np.float32)
        seasons = grp["season"].tolist()

        for end_idx in range(seq_len - 1, len(grp)):
            start_idx = end_idx - seq_len + 1
            span_days = int((dates[end_idx] - dates[start_idx]) / np.timedelta64(1, "D"))
            if span_days != seq_len - 1:
                continue  # Skip sequences spanning dropped >3-day gaps
            seqs.append(X_vals[start_idx : end_idx + 1])
            targets.append(float(y_vals[end_idx]))
            meta_rows.append({
                "City": city,
                "Date": pd.Timestamp(dates[end_idx]),
                "season": seasons[end_idx],
            })

    return np.asarray(seqs, dtype=np.float32), np.asarray(targets, dtype=np.float32), pd.DataFrame(meta_rows)


def _train_lstm_model(
    X_train_seq: np.ndarray,
    y_train: np.ndarray,
    X_val_seq: np.ndarray,
    y_val: np.ndarray,
    scaler: StandardScaler,
) -> SequenceLSTMRegressor:
    """Train a 7-day multivariate Sequence LSTM regressor via BPTT & Adam."""
    n_train, seq_len, n_feat = X_train_seq.shape
    X_tr_scaled = scaler.transform(X_train_seq.reshape(-1, n_feat)).reshape(n_train, seq_len, n_feat)
    X_va_scaled = scaler.transform(X_val_seq.reshape(-1, n_feat)).reshape(len(X_val_seq), seq_len, n_feat)

    model = SequenceLSTMRegressor(
        input_dim=n_feat,
        hidden_dim=48,
        lr=3e-3,
        epochs=40,
        batch_size=256,
        patience=7,
        seed=SEED,
    )
    model.fit(X_tr_scaled, y_train, X_val=X_va_scaled, y_val=y_val)
    return model


def _save_evaluation_plots(eval_df_t1: pd.DataFrame, model_table_t1: List[Dict[str, Any]]) -> None:
    """Generate evaluation figures: model comparison, predicted vs actual, seasonal MAE, failure timeline."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")

    # 1. Model Comparison Bar Chart (Test 2020 MAE & RMSE)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    models = [r["model"] for r in model_table_t1]
    maes = [r["test_2020"]["mae"] for r in model_table_t1]
    rmses = [r["test_2020"]["rmse"] for r in model_table_t1]
    x = np.arange(len(models))
    w = 0.35
    ax.bar(x - w / 2, maes, width=w, label="MAE (Test 2020)", color="#38bdf8")
    ax.bar(x + w / 2, rmses, width=w, label="RMSE (Test 2020)", color="#f97316")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Error (AQI points)")
    ax.set_title("24-Hour AQI Forecasting Model Comparison (Held-Out Test 2020)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Predicted vs Actual scatter (Test 2020 XGBoost vs Persistence)
    test_only = eval_df_t1[eval_df_t1["split"] == "test_2020"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, col, title, color in [
        (axes[0], "pred_xgboost", "XGBoost Predicted vs Actual (Test 2020)", "#38bdf8"),
        (axes[1], "pred_lstm", "LSTM Predicted vs Actual (Test 2020)", "#a855f7"),
    ]:
        sub = test_only.dropna(subset=[col])
        ax.scatter(sub["actual"], sub[col], alpha=0.25, s=12, color=color)
        lim = max(sub["actual"].max(), sub[col].max(), 450)
        ax.plot([0, lim], [0, lim], "--", color="#f59e0b", linewidth=1.6)
        ax.set_xlabel("Actual Next-Day AQI")
        ax.set_ylabel("Predicted Next-Day AQI")
        ax.set_title(title)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "predicted_vs_actual_t1.png", dpi=150)
    plt.close(fig)

    # 3. Seasonal MAE across 2019 Val + 2020 Test
    seasons = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
    fig, ax = plt.subplots(figsize=(10, 5))
    for model_col, label, color in [
        ("pred_persistence", "Persistence", "#94a3b8"),
        ("pred_rf", "Random Forest", "#10b981"),
        ("pred_xgboost", "XGBoost", "#38bdf8"),
        ("pred_lstm", "LSTM", "#a855f7"),
    ]:
        s_maes = []
        for s in seasons:
            sub = eval_df_t1[(eval_df_t1["season"] == s) & (eval_df_t1[model_col].notna())]
            s_maes.append(mean_absolute_error(sub["actual"], sub[model_col]) if len(sub) else 0.0)
        ax.plot(seasons, s_maes, marker="o", linewidth=2.2, label=label, color=color)
    ax.set_ylabel("MAE (AQI)")
    ax.set_title("Seasonal Forecasting Error (Validation 2019 + Test 2020)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "seasonal_mae_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Failure Cases Spotlight: Delhi Oct-Nov 2019 (Crop burning + Diwali) & Mar-Apr 2020 (Lockdown)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    delhi_2019 = eval_df_t1[
        (eval_df_t1["City"] == "Delhi")
        & (eval_df_t1["Date"] >= "2019-10-10")
        & (eval_df_t1["Date"] <= "2019-11-25")
    ].sort_values("Date")
    axes[0].plot(delhi_2019["Date"], delhi_2019["actual"], label="Actual AQI", color="#f59e0b", linewidth=2)
    axes[0].plot(delhi_2019["Date"], delhi_2019["pred_xgboost"], label="XGBoost Pred", color="#38bdf8", linewidth=1.8)
    axes[0].set_title("Failure Case: Delhi Post-Monsoon Diwali & Crop Burning (2019)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.2)

    delhi_2020 = eval_df_t1[
        (eval_df_t1["City"] == "Delhi")
        & (eval_df_t1["Date"] >= "2020-03-01")
        & (eval_df_t1["Date"] <= "2020-04-30")
    ].sort_values("Date")
    axes[1].plot(delhi_2020["Date"], delhi_2020["actual"], label="Actual AQI", color="#f59e0b", linewidth=2)
    axes[1].plot(delhi_2020["Date"], delhi_2020["pred_xgboost"], label="XGBoost Pred", color="#38bdf8", linewidth=1.8)
    axes[1].set_title("Regime Shift: Delhi COVID-19 Lockdown Drop (Mar–Apr 2020)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "failure_cases_timeline.png", dpi=150)
    plt.close(fig)


def train_and_evaluate() -> Dict[str, Any]:
    """Run full Step 5->6->7 pipeline: feature engineering, chronological training, evaluation, and SHAP."""
    if not FEATURES_CSV.exists():
        feat_df = build_feature_dataset(save=True)
    else:
        feat_df = pd.read_csv(FEATURES_CSV)

    feat_df["Date"] = pd.to_datetime(feat_df["Date"])
    feat_df = feat_df.sort_values(["Date", "City"]).reset_index(drop=True)

    train_mask = feat_df["Date"] <= "2018-12-31"
    val_mask = (feat_df["Date"] >= "2019-01-01") & (feat_df["Date"] <= "2019-12-31")
    test_mask = feat_df["Date"] >= "2020-01-01"

    train_df = feat_df[train_mask].copy()
    val_df = feat_df[val_mask].copy()
    test_df = feat_df[test_mask].copy()
    train_val_df = feat_df[train_mask | val_mask].copy()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tscv = TimeSeriesSplit(n_splits=3)

    # Fit shared LSTM StandardScaler strictly on Train
    lstm_scaler = StandardScaler()
    lstm_scaler.fit(train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
    joblib.dump(lstm_scaler, MODELS_DIR / "lstm_scaler.joblib")

    horizon_configs = [
        ("24h", "t1", "target_aqi_t1"),
        ("48h", "t2", "target_aqi_t2"),
    ]

    summary_tables: Dict[str, List[Dict[str, Any]]] = {}
    best_params_log: Dict[str, Any] = {}
    eval_frames: Dict[str, pd.DataFrame] = {}

    for horizon_label, tag, target_col in horizon_configs:
        print(f"[train] === Training Horizon {horizon_label} ({target_col}) ===")
        X_tr, y_tr = train_df[FEATURE_COLUMNS], train_df[target_col].to_numpy()
        X_va, y_va = val_df[FEATURE_COLUMNS], val_df[target_col].to_numpy()
        X_tv, y_tv = train_val_df[FEATURE_COLUMNS], train_val_df[target_col].to_numpy()
        X_te, y_te = test_df[FEATURE_COLUMNS], test_df[target_col].to_numpy()

        # 1. Random Forest tuned with TimeSeriesSplit on Train (2015-2018)
        # Note: n_jobs=1 on outer search avoids nested joblib contention with inner n_jobs=-1
        rf_search = RandomizedSearchCV(
            RandomForestRegressor(random_state=SEED, n_jobs=-1),
            param_distributions={
                "n_estimators": [120, 180],
                "max_depth": [12, 16, None],
                "min_samples_leaf": [2, 4, 8],
                "max_features": ["sqrt", 0.7],
            },
            n_iter=6,
            cv=tscv,
            scoring="neg_mean_absolute_error",
            random_state=SEED,
            n_jobs=1,
        )
        rf_search.fit(X_tr, y_tr)
        rf_best_params = rf_search.best_params_
        rf_val_model = rf_search.best_estimator_
        rf_val_pred = rf_val_model.predict(X_va)
        print(f"[train] {horizon_label} RF tuned: {rf_best_params}")

        # Refit with best hyperparameters on 2015-2019 for 2020 Test & production deployment
        rf_final = RandomForestRegressor(**rf_best_params, random_state=SEED, n_jobs=-1)
        rf_final.fit(X_tv, y_tv)
        rf_test_pred = rf_final.predict(X_te)
        joblib.dump(rf_final, MODELS_DIR / f"rf_{tag}.joblib")

        # 2. XGBoost tuned with TimeSeriesSplit on Train (2015-2018)
        xgb_search = RandomizedSearchCV(
            XGBRegressor(objective="reg:absoluteerror", random_state=SEED, n_jobs=-1, tree_method="hist"),
            param_distributions={
                "n_estimators": [200, 350, 500],
                "max_depth": [4, 5, 6],
                "learning_rate": [0.03, 0.05, 0.08],
                "subsample": [0.8, 0.9, 1.0],
                "colsample_bytree": [0.75, 0.9, 1.0],
            },
            n_iter=8,
            cv=tscv,
            scoring="neg_mean_absolute_error",
            random_state=SEED,
            n_jobs=1,
        )
        xgb_search.fit(X_tr, y_tr)
        xgb_best_params = xgb_search.best_params_
        xgb_val_model = xgb_search.best_estimator_
        xgb_val_pred = xgb_val_model.predict(X_va)
        print(f"[train] {horizon_label} XGBoost tuned: {xgb_best_params}")

        xgb_final = XGBRegressor(
            **xgb_best_params,
            objective="reg:absoluteerror",
            random_state=SEED,
            n_jobs=-1,
            tree_method="hist",
        )
        xgb_final.fit(X_tv, y_tv)
        xgb_test_pred = xgb_final.predict(X_te)
        joblib.dump(xgb_final, MODELS_DIR / f"xgb_{tag}.joblib")

        best_params_log[horizon_label] = {"rf": rf_best_params, "xgb": xgb_best_params}

        # 3. LSTM (7-day lookback sequences)
        X_seq_tr, y_seq_tr, _ = _build_lstm_sequences(train_df, target_col, seq_len=7)
        X_seq_va, y_seq_va, meta_seq_va = _build_lstm_sequences(val_df, target_col, seq_len=7)
        X_seq_te, y_seq_te, meta_seq_te = _build_lstm_sequences(test_df, target_col, seq_len=7)

        lstm_model = _train_lstm_model(X_seq_tr, y_seq_tr, X_seq_va, y_seq_va, lstm_scaler)
        n_feat = X_seq_va.shape[2]
        lstm_val_pred_seq = lstm_model.predict(
            lstm_scaler.transform(X_seq_va.reshape(-1, n_feat)).reshape(len(X_seq_va), 7, n_feat),
        ).reshape(-1)
        lstm_test_pred_seq = lstm_model.predict(
            lstm_scaler.transform(X_seq_te.reshape(-1, n_feat)).reshape(len(X_seq_te), 7, n_feat),
        ).reshape(-1)
        joblib.dump(lstm_model, MODELS_DIR / f"lstm_{tag}.joblib")

        # Align predictions onto Val + Test DataFrame
        val_eval = val_df[["City", "Date", "season", "festival_flag", "crop_burning_flag", "aqi_t"]].copy()
        val_eval["split"] = "val_2019"
        val_eval["actual"] = y_va
        val_eval["pred_persistence"] = val_eval["aqi_t"]
        val_eval["pred_rf"] = np.clip(rf_val_pred, 0, 750)
        val_eval["pred_xgboost"] = np.clip(xgb_val_pred, 0, 750)
        meta_seq_va["pred_lstm"] = np.clip(lstm_val_pred_seq, 0, 750)
        val_eval = val_eval.merge(meta_seq_va[["City", "Date", "pred_lstm"]], on=["City", "Date"], how="left")

        test_eval = test_df[["City", "Date", "season", "festival_flag", "crop_burning_flag", "aqi_t"]].copy()
        test_eval["split"] = "test_2020"
        test_eval["actual"] = y_te
        test_eval["pred_persistence"] = test_eval["aqi_t"]
        test_eval["pred_rf"] = np.clip(rf_test_pred, 0, 750)
        test_eval["pred_xgboost"] = np.clip(xgb_test_pred, 0, 750)
        meta_seq_te["pred_lstm"] = np.clip(lstm_test_pred_seq, 0, 750)
        test_eval = test_eval.merge(meta_seq_te[["City", "Date", "pred_lstm"]], on=["City", "Date"], how="left")

        combined_eval = pd.concat([val_eval, test_eval], ignore_index=True)
        eval_frames[tag] = combined_eval

        # Summary table across all 4 models
        rows_summary = []
        for m_name, p_col in [
            ("Persistence", "pred_persistence"),
            ("Random Forest", "pred_rf"),
            ("XGBoost", "pred_xgboost"),
            ("LSTM", "pred_lstm"),
        ]:
            v_sub = val_eval.dropna(subset=[p_col])
            t_sub = test_eval.dropna(subset=[p_col])
            rows_summary.append({
                "model": m_name,
                "val_2019": _compute_metrics(v_sub["actual"], v_sub[p_col]),
                "test_2020": _compute_metrics(t_sub["actual"], t_sub[p_col]),
            })
        summary_tables[horizon_label] = rows_summary
        print(f"[train] {horizon_label} Test 2020 Summary:", json.dumps(rows_summary, indent=2))

    # Detailed per-city and per-season tables for 24h horizon (t+1)
    eval_t1 = eval_frames["t1"]
    test_t1 = eval_t1[eval_t1["split"] == "test_2020"]
    per_city_metrics: List[Dict[str, Any]] = []
    for city, grp in test_t1.groupby("City", sort=True):
        row = {"city": city, "n": int(len(grp))}
        for m_key, col in [("persistence", "pred_persistence"), ("rf", "pred_rf"), ("xgboost", "pred_xgboost"), ("lstm", "pred_lstm")]:
            sub = grp.dropna(subset=[col])
            if len(sub) > 0:
                m = _compute_metrics(sub["actual"], sub[col])
                row[f"{m_key}_mae"] = m["mae"]
                row[f"{m_key}_rmse"] = m["rmse"]
                row[f"{m_key}_r2"] = m["r2"]
            else:
                row[f"{m_key}_mae"] = None
                row[f"{m_key}_rmse"] = None
                row[f"{m_key}_r2"] = None
        per_city_metrics.append(row)

    per_season_metrics: List[Dict[str, Any]] = []
    for season in ["Winter", "Summer", "Monsoon", "Post-Monsoon"]:
        grp = eval_t1[eval_t1["season"] == season]
        row = {"season": season, "n": int(len(grp))}
        for m_key, col in [("persistence", "pred_persistence"), ("rf", "pred_rf"), ("xgboost", "pred_xgboost"), ("lstm", "pred_lstm")]:
            sub = grp.dropna(subset=[col])
            if len(sub) > 0:
                m = _compute_metrics(sub["actual"], sub[col])
                row[f"{m_key}_mae"] = m["mae"]
                row[f"{m_key}_rmse"] = m["rmse"]
                row[f"{m_key}_r2"] = m["r2"]
        per_season_metrics.append(row)

    # Large error / failure case study (top absolute errors on 2019-2020 XGBoost)
    eval_t1["abs_err_xgb"] = (eval_t1["actual"] - eval_t1["pred_xgboost"]).abs()

    def _classify_failure(r: pd.Series) -> str:
        if r["festival_flag"] == 1:
            return "Diwali Festival Fireworks Spike"
        if r["crop_burning_flag"] == 1:
            return "North India Stubble-Burning Episode"
        if pd.Timestamp("2020-03-22") <= r["Date"] <= pd.Timestamp("2020-05-05"):
            return "COVID-19 Lockdown Regime Shift"
        if r["actual"] > r["pred_xgboost"] + 80:
            return "Sudden Unmodeled Emission / Dust Spike"
        return "Rapid Meteorological Dispersion Drop"

    top_errors = eval_t1.sort_values("abs_err_xgb", ascending=False).head(15).copy()
    top_errors["cause_category"] = top_errors.apply(_classify_failure, axis=1)
    failure_cases = [
        {
            "city": r["City"],
            "date": r["Date"].strftime("%Y-%m-%d"),
            "season": r["season"],
            "actual_aqi": round(float(r["actual"]), 1),
            "predicted_xgb": round(float(r["pred_xgboost"]), 1),
            "abs_error": round(float(r["abs_err_xgb"]), 1),
            "cause_category": r["cause_category"],
        }
        for _, r in top_errors.iterrows()
    ]

    # Sample predicted vs actual points for interactive frontend plotting
    scatter_sample_df = test_t1.sample(min(600, len(test_t1)), random_state=SEED)
    scatter_sample = [
        {
            "city": r["City"],
            "date": r["Date"].strftime("%Y-%m-%d"),
            "season": r["season"],
            "actual": round(float(r["actual"]), 1),
            "xgb": round(float(r["pred_xgboost"]), 1),
            "rf": round(float(r["pred_rf"]), 1),
            "lstm": None if pd.isna(r["pred_lstm"]) else round(float(r["pred_lstm"]), 1),
            "persistence": round(float(r["pred_persistence"]), 1),
        }
        for _, r in scatter_sample_df.iterrows()
    ]

    _save_evaluation_plots(eval_t1, summary_tables["24h"])
    shap_summary = generate_global_shap_artifacts(
        model_path=str(MODELS_DIR / "xgb_t1.joblib"),
        sample_df=feat_df[val_mask | test_mask].sample(min(1000, int((val_mask | test_mask).sum())), random_state=SEED),
    )

    # Save feature schema & evaluation report
    with open(MODELS_DIR / "feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(FEATURE_COLUMNS, f, indent=2)

    report = {
        "splits": {
            "train": {"range": "2015-01-01 to 2018-12-31", "rows": int(len(train_df))},
            "val": {"range": "2019-01-01 to 2019-12-31", "rows": int(len(val_df))},
            "test": {"range": "2020-01-01 to 2020-07-01", "rows": int(len(test_df))},
        },
        "best_hyperparameters": best_params_log,
        "summary_tables": summary_tables,
        "per_city_test_2020": per_city_metrics,
        "per_season_val_test": per_season_metrics,
        "failure_cases": failure_cases,
        "scatter_sample_test_2020": scatter_sample,
        "global_shap_top_10": shap_summary["global_importance"][:10],
        "limitations": [
            "Historical training data spans 2015–July 2020; sudden policy shocks (e.g. COVID-19 lockdowns) and hyper-local firework spikes (Diwali) induce temporary distribution shifts.",
            "Several newer monitoring cities (Aizawl, Bhopal, Chandigarh, Ernakulam, Kochi) began reporting in 2019–2020, giving zero 2015–2018 training history for those specific locations.",
            "Daily city-level averages smooth sharp intra-day rush-hour peaks and local roadside hotspots; CPCB official AQI uses 8-hour rolling maxima for CO/O3.",
            "External live weather/AQ API calls depend on network availability; when offline, AirSense cleanly falls back to CAMS NetCDF 0.4°/1.2° gridded forecasts and SQLite history.",
        ],
    }
    with open(MODELS_DIR / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[train] Complete! Models and evaluation_report.json saved to {MODELS_DIR}")
    return report


if __name__ == "__main__":
    train_and_evaluate()
