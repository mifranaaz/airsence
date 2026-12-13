import { loadBundle } from './_lib/data.js';
import { sendJson } from './_lib/engine.js';

export default function handler(_req, res) {
  const bundle = loadBundle('cities_summary.json');
  return sendJson(res, 200, {
    count: bundle.cities.length,
    cams_timestamp_utc: bundle.cams_timestamp_utc,
    cities: bundle.cities,
  });
}
