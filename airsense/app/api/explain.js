import { loadBundle } from './_lib/data.js';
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
  const horizon = q.horizon || '24h';
  if (horizon !== '24h' && horizon !== '48h') {
    return sendJson(res, 400, { detail: "horizon must be '24h' or '48h'" });
  }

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
  const is24 = horizon === '24h';
  const exp = explainSinglePrediction(
    is24 ? preds.xgbT1 : preds.xgbT2,
    is24 ? preds.f24.vector : preds.f48.vector,
    is24 ? preds.forecast24h.aqi : preds.forecast48h.aqi,
    is24 ? 'tomorrow (24h)' : 'day after tomorrow (48h)',
    10,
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
    shapDrivers: exp.top_drivers,
  });

  const shapGlobal = loadBundle('shap_global.json');
  return sendJson(res, 200, {
    city: st.city,
    horizon,
    model: 'xgboost',
    source: st.source,
    observation_date: st.observation_date,
    ...exp,
    aqi_change_analysis: changeAnalysis,
    global_importance: shapGlobal.global_importance,
  });
}
