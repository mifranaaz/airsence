import { loadBundle } from './_lib/data.js';
import { sendJson } from './_lib/engine.js';

export default function handler(_req, res) {
  const { cities } = loadBundle('cities_summary.json');
  return sendJson(res, 200, {
    status: 'ok',
    runtime: 'vercel-nodejs-serverless',
    timestamp_utc: new Date().toISOString(),
    models_loaded: ['xgb_t1', 'xgb_t2'],
    cities_count: cities.length,
    cams_scopes: ['india (0.4 deg)', 'global (1.2 deg)'],
  });
}
