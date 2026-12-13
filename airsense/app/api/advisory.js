import { buildCurrentState, getHealthAdvisory, sendJson } from './_lib/engine.js';

export default async function handler(req, res) {
  const q = req.query || {};
  const city = q.city || 'Delhi';
  const profile = q.profile || 'general';
  const st = await buildCurrentState({
    city,
    source: q.source || 'auto',
    lat: q.lat ?? null,
    lon: q.lon ?? null,
  });
  if (!st) return sendJson(res, 404, { detail: `Location '${city}' not found` });

  const aqiVal = q.aqi !== undefined && q.aqi !== null && q.aqi !== '' ? Number(q.aqi) : Number(st.cpcb.aqi);
  const dom = q.dominant_pollutant || st.cpcb.dominant_pollutant || 'PM2.5';
  return sendJson(res, 200, getHealthAdvisory({
    aqiValue: aqiVal,
    profile,
    dominantPollutant: dom,
    city: st.city,
    pollutants: st.pollutants,
  }));
}
