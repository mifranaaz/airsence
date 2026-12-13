import { getCamsGridPayload, sendJson } from './_lib/engine.js';

export default function handler(req, res) {
  const q = req.query || {};
  const scope = q.scope || 'india';
  const step = Number(q.step || 0);
  if (scope !== 'india' && scope !== 'global') {
    return sendJson(res, 400, { detail: "scope must be 'india' or 'global'" });
  }
  return sendJson(res, 200, getCamsGridPayload(scope, step));
}
