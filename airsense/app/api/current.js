import { buildCurrentState, sendJson } from './_lib/engine.js';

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

  return sendJson(res, 200, {
    city: st.city,
    state: st.meta.state,
    country: st.meta.country || 'India',
    region: st.meta.region,
    latitude: st.meta.lat,
    longitude: st.meta.lon,
    is_dataset_city: Boolean(st.meta.is_dataset_city),
    source: st.source,
    observation_date: st.observation_date,
    observation_timestamp: st.observation_timestamp,
    server_time_utc: new Date().toISOString(),
    aqi: st.cpcb.aqi,
    category: st.cpcb.category,
    color: st.cpcb.color,
    impact: st.cpcb.impact,
    dominant_pollutant: st.cpcb.dominant_pollutant,
    sub_indices: st.cpcb.sub_indices,
    cpcb_criteria_met: st.cpcb.cpcb_criteria_met,
    pollutants: st.pollutants,
    weather: st.weather,
    stagnation_index: st.stagnation_index,
    is_stagnant: st.is_stagnant,
    hazardous_sources: st.hazardous_sources,
    cams_snapshot: st.cams_snapshot,
    stations: [],
  });
}
