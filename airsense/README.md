# AirSense – Explainable AQI Forecasting & Personalized Health Advisory

An end-to-end environmental intelligence platform combining CPCB historical air quality observations (2015–2020 across 26 Indian cities), Open-Meteo daily meteorological records, ECMWF/CAMS surface particulate NetCDF forecasts (`0.4°` India & `1.2°` Global), SQLite persistence, multi-model AQI forecasting (`Persistence`, `Random Forest`, `XGBoost`, `LSTM`), SHAP explainability, personalized health advisories, and an interactive **Three.js 3D WebGL Observatory**.

## Project Structure

```
airsense/
  data/
    raw/              # city_day.csv, stations.csv, weather_city_day.csv, CAMS .nc grids
    processed/        # cleaned_city_weather.csv, features_city_weather.csv
    airsense.db       # SQLite database (cities, stations, air_quality_daily, forecast_logs, user_feedback)
  notebooks/          # 01_eda_and_cleaning.ipynb, 02_modeling_and_explainability.ipynb
  src/
    config.py         # City metadata, CPCB category colors, paths, Diwali calendar
    collect_weather.py# Open-Meteo historical & live meteorological/AQ collectors
    cams_loader.py    # CF-1.7 NetCDF reader & bilinear spatial extractor for CAMS .nc files
    aqi.py            # Official CPCB NAQI piecewise-linear sub-index engine & validator
    eda_clean.py      # Step 3 EDA diagnostics, outlier capping, <=3d time interpolation, gap drop
    features.py       # Step 5 causal time, Diwali/crop-burning flags, lag/rolling & weather interactions
    lstm_numpy.py     # Pure-NumPy BPTT Sequence LSTM regressor (7-day window, Adam, Huber loss)
    train.py          # Step 6 chronological split (2015-18 / 2019 / 2020) & TimeSeriesSplit tuning
    explain.py        # Step 7 SHAP TreeExplainer & plain-language forecast narrative generator
    advisory.py       # Step 8 CPCB category x user profile advisory lookup matrix
    db.py             # SQLite schema initialization, seeding, query & feedback helpers
  api/
    main.py           # Step 9 FastAPI server (/current, /forecast, /explain, /advisory, /cams-grid, ...)
  app/                # Step 10 React + Three.js 3D Observatory + Recharts interactive dashboard
  models/             # Saved joblib models, evaluation_report.json, shap_global_importance.json
  reports/figures/    # High-resolution EDA, validation, model comparison, and SHAP summary plots
  tests/              # Automated end-to-end pytest verification suite
```

## Key Verified Results

- **EDA & CPCB Engine Validation**:
  - Raw `city_day.csv`: `29,531` rows (`2015-01-01` to `2020-07-01`) merged with `29,531` Open-Meteo meteorological rows.
  - Interpolated `787` short-gap (`<= 3 days`) AQI rows, dropped `4,444` long-gap rows, and capped impossible sensor glitches (`263` AQI spikes `> 650`, `265` CO glitches `> 35 mg/m³`) resulting in `25,087` cleaned daily records across `26` cities.
  - CPCB AQI engine achieved **Pearson `r = 0.9243`** against dataset AQI (`<= 500`) after cleaning.
- **Chronological Forecasting Performance (`24h` / `t+1`)**:
  - **Persistence Baseline**: Val 2019 `MAE = 26.72`, `R² = 0.8301` | Test 2020 `MAE = 18.31`, `RMSE = 33.24`, `R² = 0.8070`
  - **Random Forest**: Val 2019 `MAE = 21.30`, `R² = 0.9015` | Test 2020 `MAE = 15.45`, `RMSE = 25.92`, `R² = 0.8826`, `Bucket Acc = 79.66%`
  - **XGBoost**: Val 2019 `MAE = 21.01`, `R² = 0.8996` | Test 2020 `MAE = 15.70`, `RMSE = 26.63`, `R² = 0.8761`, `Bucket Acc = 79.28%`
- **Chronological Forecasting Performance (`48h` / `t+2`)**:
  - **Persistence Baseline**: Val 2019 `MAE = 37.85`, `R² = 0.6835` | Test 2020 `MAE = 25.98`, `R² = 0.6227`
  - **XGBoost (Best 48h)**: Val 2019 `MAE = 32.65`, `R² = 0.7882` | Test 2020 `MAE = 23.51`, `RMSE = 38.52`, `R² = 0.7357`

## Running Locally

1. **Start the FastAPI Backend & Built 3D Web App**:
   ```bash
   uvicorn airsense.api.main:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000` in your browser (serves both the 3D frontend and `/docs` API Swagger UI).

2. **Optional Vite Dev Mode (Frontend)**:
   ```bash
   cd airsense/app
   npm run dev
   ```
   Then open `http://127.0.0.1:5173`.

3. **Run Automated Tests**:
   ```bash
   python -m pytest -v airsense/tests/test_pipeline.py
   ```
