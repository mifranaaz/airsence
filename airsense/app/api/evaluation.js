import { loadBundle } from './_lib/data.js';
import { sendJson } from './_lib/engine.js';

export default function handler(_req, res) {
  const evalSummary = loadBundle('evaluation_summary.json');
  return sendJson(res, 200, evalSummary);
}
