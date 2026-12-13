import { geocodeLocation, sendJson } from './_lib/engine.js';

export default async function handler(req, res) {
  const q = String(req.query?.q || '').trim();
  if (!q) return sendJson(res, 400, { detail: 'Missing query parameter q' });
  const results = await geocodeLocation(q, 6);
  return sendJson(res, 200, { query: q, count: results.length, results });
}
