import { computeCpcbAqi } from './_lib/aqi.js';
import { loadBundle } from './_lib/data.js';
import { sendJson } from './_lib/engine.js';
import { fetchLiveWeatherAndAqByCoords, resolveLocation } from './_lib/weather_live.js';

export default async function handler(req, res) {
  const q = req.query || {};
  const city = q.city || 'Delhi';
  const days = Math.min(Math.max(Number(q.days || 365), 7), 2200);
  const loc = await resolveLocation(city, { lat: q.lat ?? null, lon: q.lon ?? null });
  if (!loc) return sendJson(res, 404, { detail: `Location '${city}' not found` });

  const trendsMap = loadBundle('trends_26cities.json');
  const rawArr = loc.is_dataset_city ? (trendsMap[loc.name] || []) : [];
  let records = rawArr.slice(-days).map(([d, aqi, pm25]) => ({ Date: d, AQI: aqi, 'PM2.5': pm25 }));
  const hasHistoricalDb = records.length > 0;

  if (!hasHistoricalDb) {
    const live = await fetchLiveWeatherAndAqByCoords(loc.lat, loc.lon);
    records = (live?.past_daily_history || []).map((r) => ({
      Date: r.Date,
      AQI: r.AQI,
      'PM2.5': r['PM2.5'],
      dominant_pollutant: computeCpcbAqi(r, { strictCpcb: false }).dominant_pollutant || 'PM2.5',
    }));
  }

  const byMonth = new Map();
  for (const r of records) {
    const m = Number(r.Date.slice(5, 7));
    if (!byMonth.has(m)) byMonth.set(m, { sumAqi: 0, sumPm: 0, count: 0 });
    const b = byMonth.get(m);
    if (r.AQI !== null && r.AQI !== undefined) {
      b.sumAqi += Number(r.AQI);
      b.sumPm += Number(r['PM2.5'] ?? 0);
      b.count += 1;
    }
  }
  const monthlyProfile = Array.from(byMonth.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([month, b]) => ({
      month,
      AQI: Number((b.sumAqi / Math.max(b.count, 1)).toFixed(2)),
      'PM2.5': Number((b.sumPm / Math.max(b.count, 1)).toFixed(2)),
    }));

  return sendJson(res, 200, {
    city: loc.name,
    has_historical_db: hasHistoricalDb,
    days_returned: records.length,
    series: records,
    monthly_profile: monthlyProfile,
  });
}
