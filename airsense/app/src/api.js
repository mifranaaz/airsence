const API_BASE = import.meta?.env?.VITE_API_BASE
  ?? (typeof window !== 'undefined' && window.location.port === '5173' ? '/api' : '');

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`API ${path} failed (${res.status}): ${errText}`);
  }
  return res.json();
}

function locParams(loc, extra = {}) {
  const params = new URLSearchParams();
  params.set('city', typeof loc === 'string' ? loc : loc.name);
  if (loc && typeof loc === 'object' && loc.latitude !== undefined && loc.longitude !== undefined) {
    params.set('lat', String(loc.latitude));
    params.set('lon', String(loc.longitude));
    if (loc.state) params.set('state', loc.state);
    if (loc.country) params.set('country', loc.country);
  }
  Object.entries(extra).forEach(([k, v]) => {
    if (v !== null && v !== undefined) params.set(k, String(v));
  });
  return params.toString();
}

export const api = {
  health: () => request('/health'),
  cities: () => request('/cities'),
  searchLocation: (q) => request(`/search-location?q=${encodeURIComponent(q)}`),
  current: (loc, source = 'auto') => request(`/current?${locParams(loc, { source })}`),
  forecast: (loc, model = 'xgboost', source = 'auto') =>
    request(`/forecast?${locParams(loc, { model, source })}`),
  explain: (loc, horizon = '24h', source = 'auto') =>
    request(`/explain?${locParams(loc, { horizon, source })}`),
  advisory: ({ loc, profile, aqi, dominant_pollutant, source = 'auto' }) =>
    request(`/advisory?${locParams(loc, { profile, aqi, dominant_pollutant, source })}`),
  calculateAqi: (payload) =>
    request('/calculate-aqi', { method: 'POST', body: JSON.stringify(payload) }),
  trends: (loc, days = 365) => request(`/trends?${locParams(loc, { days })}`),
  camsGrid: (scope = 'india', step = 0) =>
    request(`/cams-grid?scope=${encodeURIComponent(scope)}&step=${step}`),
  evaluation: () => request('/evaluation'),
  forecastLogs: (limit = 10) => request(`/forecast-logs?limit=${limit}`),
  getFeedback: () => request('/feedback'),
  submitFeedback: (payload) =>
    request('/feedback', { method: 'POST', body: JSON.stringify(payload) }),
  figureUrl: (filename) => `${API_BASE}/figures/${filename}`,
};
