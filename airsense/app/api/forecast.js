import { computeCpcbAqi } from './_lib/aqi.js';
import {
  analyzeAqiChangeReasons,
  buildCurrentState,
  explainSinglePrediction,
  predictXGBForState,
  sendJson,
} from './_lib/engine.js';

export default async function handler(req, res) {
  const q = req.query || {};
  const city = q.city || 'Delhi';
  const st = await buildCurrentState({
    city,
    source: q.source || 'auto',
    lat: q.lat ?? null,
    lon: q.lon ?? null,
    state: q.state || null,
    country: q.country || null,
  });
  if (!st) return sendJson(res, 404, { detail: `Location '${city}' not found` });

  const preds = predictXGBForState(st);
  const xgbExp = explainSinglePrediction(
    preds.xgbT1,
    preds.f24.vector,
    preds.forecast24h.aqi,
    'tomorrow',
    5,
  );
  const changeAnalysis = analyzeAqiChangeReasons({
    currentAqi: Number(st.cpcb.aqi),
    forecast24hAqi: preds.forecast24h.aqi,
    forecast48hAqi: preds.forecast48h.aqi,
    pollutants: st.pollutants,
    weatherNow: st.weather,
    weather24h: preds.weather24h,
    weather48h: preds.weather48h,
    recentHistory: st.recent_history,
    shapDrivers: xgbExp.top_drivers,
  });

  const camsCurve = st.cams_series.map((pt) => {
    const cpcbPt = computeCpcbAqi({ 'PM2.5': pt.pm25_ug_m3, PM10: pt.pm10_ug_m3 }, { strictCpcb: false });
    return { ...pt, cams_aqi: cpcbPt.aqi, category: cpcbPt.category, color: cpcbPt.color };
  });

  return sendJson(res, 200, {
    city: st.city,
    source: st.source,
    observation_date: st.observation_date,
    observation_timestamp: st.observation_timestamp,
    selected_model: 'xgboost',
    current: {
      aqi: st.cpcb.aqi,
      category: st.cpcb.category,
      color: st.cpcb.color,
      dominant_pollutant: st.cpcb.dominant_pollutant,
    },
    forecast_24h: preds.forecast24h,
    forecast_48h: preds.forecast48h,
    all_models: {
      xgboost: { t1_24h: preds.forecast24h, t2_48h: preds.forecast48h },
    },
    cams_48h_curve: camsCurve,
    weather_forecast: st.weather_forecast,
    weather_48h_steps: st.weather_48h_steps,
    weather_24h_used: preds.weather24h,
    weather_48h_used: preds.weather48h,
    quick_explanation: xgbExp.narrative,
    aqi_change_analysis: changeAnalysis,
  });
}
