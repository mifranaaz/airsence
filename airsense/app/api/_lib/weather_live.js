import { computeCpcbAqi } from './aqi.js';
import { loadBundle } from './data.js';

const EXTRA_INDIAN_LOCATIONS = {
  Pune: { lat: 18.5204, lon: 73.8567, state: 'Maharashtra', country: 'India' },
  Surat: { lat: 21.1702, lon: 72.8311, state: 'Gujarat', country: 'India' },
  Kanpur: { lat: 26.4499, lon: 80.3319, state: 'Uttar Pradesh', country: 'India' },
  Nagpur: { lat: 21.1458, lon: 79.0882, state: 'Maharashtra', country: 'India' },
  Indore: { lat: 22.7196, lon: 75.8577, state: 'Madhya Pradesh', country: 'India' },
  Varanasi: { lat: 25.3176, lon: 82.9739, state: 'Uttar Pradesh', country: 'India' },
  Agra: { lat: 27.1767, lon: 78.0081, state: 'Uttar Pradesh', country: 'India' },
  Noida: { lat: 28.5355, lon: 77.391, state: 'Uttar Pradesh', country: 'India' },
  Ghaziabad: { lat: 28.6692, lon: 77.4538, state: 'Uttar Pradesh', country: 'India' },
  Faridabad: { lat: 28.4089, lon: 77.3178, state: 'Haryana', country: 'India' },
  Vadodara: { lat: 22.3072, lon: 73.1812, state: 'Gujarat', country: 'India' },
  Nashik: { lat: 19.9975, lon: 73.7898, state: 'Maharashtra', country: 'India' },
  Ludhiana: { lat: 30.901, lon: 75.8573, state: 'Punjab', country: 'India' },
  Bhubaneswar: { lat: 20.2961, lon: 85.8245, state: 'Odisha', country: 'India' },
  Ranchi: { lat: 23.3441, lon: 85.3096, state: 'Jharkhand', country: 'India' },
  Dehradun: { lat: 30.3165, lon: 78.0322, state: 'Uttarakhand', country: 'India' },
  Mysuru: { lat: 12.2958, lon: 76.6394, state: 'Karnataka', country: 'India' },
  Madurai: { lat: 9.9252, lon: 78.1198, state: 'Tamil Nadu', country: 'India' },
};

export async function geocodeLocation(query, limit = 6) {
  const q = String(query || '').trim();
  if (!q) return [];
  const { city_metadata: cityMeta } = loadBundle('cities_summary.json');
  const matches = [];
  const seen = new Set();

  for (const [city, meta] of Object.entries(cityMeta)) {
    if (city.toLowerCase().includes(q.toLowerCase())) {
      const key = `${city.toLowerCase()}|${meta.state.toLowerCase()}`;
      seen.add(key);
      matches.push({
        name: city,
        state: meta.state,
        country: 'India',
        latitude: meta.lat,
        longitude: meta.lon,
        region: meta.region,
        is_dataset_city: true,
      });
    }
  }

  try {
    const url = `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(q)}&count=${limit}&language=en&format=json`;
    const resp = await fetch(url, { signal: AbortSignal.timeout(5000) });
    if (resp.ok) {
      const payload = await resp.json();
      for (const r of payload.results || []) {
        const name = r.name || '';
        const admin1 = r.admin1 || '';
        const country = r.country || '';
        const key = `${name.toLowerCase()}|${admin1.toLowerCase()}`;
        if (seen.has(key)) continue;
        seen.add(key);
        const lat = Number(r.latitude);
        matches.push({
          name,
          state: admin1 || country,
          country,
          latitude: Number(lat.toFixed(4)),
          longitude: Number(Number(r.longitude).toFixed(4)),
          region: country === 'India' && lat >= 25.0 ? 'North' : country || 'Global',
          is_dataset_city: Boolean(cityMeta[name]),
        });
      }
    }
  } catch {
    for (const [city, meta] of Object.entries(EXTRA_INDIAN_LOCATIONS)) {
      if (city.toLowerCase().includes(q.toLowerCase())) {
        const key = `${city.toLowerCase()}|${meta.state.toLowerCase()}`;
        if (!seen.has(key)) {
          seen.add(key);
          matches.push({
            name: city,
            state: meta.state,
            country: meta.country,
            latitude: meta.lat,
            longitude: meta.lon,
            region: 'India',
            is_dataset_city: false,
          });
        }
      }
    }
  }
  return matches.slice(0, limit);
}

export async function resolveLocation(city, { lat = null, lon = null, state = null, country = null } = {}) {
  const cleanName = String(city || '').trim();
  const { city_metadata: cityMeta } = loadBundle('cities_summary.json');

  if (lat !== null && lon !== null && !Number.isNaN(Number(lat)) && !Number.isNaN(Number(lon))) {
    const la = Number(lat);
    const lo = Number(lon);
    const isIndia = la >= 6.0 && la <= 37.5 && lo >= 68.0 && lo <= 97.5;
    return {
      name: cleanName || `Location (${la.toFixed(2)}, ${lo.toFixed(2)})`,
      lat: la,
      lon: lo,
      state: state || (isIndia ? 'India' : 'Global'),
      country: country || (isIndia ? 'India' : 'Global'),
      region: isIndia && la >= 25.0 ? 'North' : isIndia ? 'South' : 'Global',
      is_north_india: isIndia && la >= 25.0 ? 1 : 0,
      is_dataset_city: Boolean(cityMeta[cleanName]),
    };
  }

  for (const [c, meta] of Object.entries(cityMeta)) {
    if (c.toLowerCase() === cleanName.toLowerCase()) {
      return {
        name: c,
        lat: meta.lat,
        lon: meta.lon,
        state: meta.state,
        country: 'India',
        region: meta.region,
        is_north_india: meta.is_north_india,
        is_dataset_city: true,
      };
    }
  }

  for (const [c, meta] of Object.entries(EXTRA_INDIAN_LOCATIONS)) {
    if (c.toLowerCase() === cleanName.toLowerCase()) {
      return {
        name: c,
        lat: meta.lat,
        lon: meta.lon,
        state: meta.state,
        country: meta.country,
        region: meta.lat >= 25.0 ? 'North' : 'South',
        is_north_india: meta.lat >= 25.0 ? 1 : 0,
        is_dataset_city: false,
      };
    }
  }

  const geo = await geocodeLocation(cleanName, 1);
  if (geo.length > 0) {
    const top = geo[0];
    const isIndia = top.country === 'India' || (top.latitude >= 6.0 && top.latitude <= 37.5 && top.longitude >= 68.0 && top.longitude <= 97.5);
    return {
      name: top.name,
      lat: Number(top.latitude),
      lon: Number(top.longitude),
      state: top.state || top.country || 'Global',
      country: top.country || 'Global',
      region: top.region || 'Global',
      is_north_india: isIndia && top.latitude >= 25.0 ? 1 : 0,
      is_dataset_city: Boolean(cityMeta[top.name]),
    };
  }
  return null;
}

export async function fetchLiveWeatherAndAqByCoords(lat, lon) {
  try {
    const wUrl = new URL('https://api.open-meteo.com/v1/forecast');
    wUrl.search = new URLSearchParams({
      latitude: String(lat),
      longitude: String(lon),
      current: 'temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,surface_pressure,wind_direction_10m',
      hourly: 'temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,surface_pressure',
      daily: 'temperature_2m_mean,relative_humidity_2m_mean,wind_speed_10m_mean,precipitation_sum,surface_pressure_mean',
      past_days: '7',
      forecast_days: '4',
      timezone: 'auto',
    }).toString();

    const aqUrl = new URL('https://air-quality-api.open-meteo.com/v1/air-quality');
    aqUrl.search = new URLSearchParams({
      latitude: String(lat),
      longitude: String(lon),
      current: 'pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone,ammonia,dust',
      hourly: 'pm2_5,pm10,nitrogen_dioxide,sulphur_dioxide,carbon_monoxide,ozone,ammonia',
      past_days: '7',
      forecast_days: '3',
      timezone: 'auto',
    }).toString();

    const [wResp, aqResp] = await Promise.all([
      fetch(wUrl, { signal: AbortSignal.timeout(5500) }),
      fetch(aqUrl, { signal: AbortSignal.timeout(5500) }),
    ]);
    if (!wResp.ok || !aqResp.ok) return null;

    const [wData, aqData] = await Promise.all([wResp.json(), aqResp.json()]);
    const curW = wData.current || {};
    const dailyW = wData.daily || {};
    const hourlyW = wData.hourly || {};
    const curAq = aqData.current || {};
    const hourlyAq = aqData.hourly || {};

    const coUg = curAq.carbon_monoxide;
    const coMg = coUg !== null && coUg !== undefined ? Number((Number(coUg) / 1000).toFixed(3)) : null;

    // Aggregate past 7 days + today daily AQ averages
    const aqTimes = hourlyAq.time || [];
    const curDateStr = String(curAq.time || curW.time || '').slice(0, 10);
    const byDate = new Map();
    const keys = [
      ['PM2.5', 'pm2_5', 1],
      ['PM10', 'pm10', 1],
      ['NO2', 'nitrogen_dioxide', 1],
      ['SO2', 'sulphur_dioxide', 1],
      ['CO', 'carbon_monoxide', 0.001],
      ['O3', 'ozone', 1],
      ['NH3', 'ammonia', 1],
    ];
    for (let i = 0; i < aqTimes.length; i += 1) {
      const d = aqTimes[i].slice(0, 10);
      if (curDateStr && d > curDateStr) continue;
      if (!byDate.has(d)) {
        const init = {};
        for (const [pol] of keys) init[pol] = { sum: 0, count: 0 };
        byDate.set(d, init);
      }
      const bucket = byDate.get(d);
      for (const [pol, rawK, scale] of keys) {
        const val = hourlyAq[rawK]?.[i];
        if (val !== null && val !== undefined && !Number.isNaN(Number(val))) {
          bucket[pol].sum += Number(val) * scale;
          bucket[pol].count += 1;
        }
      }
    }

    const pastDailyHistory = [];
    for (const d of Array.from(byDate.keys()).sort()) {
      const bucket = byDate.get(d);
      const pols = {};
      for (const [pol] of keys) {
        pols[pol] = bucket[pol].count > 0 ? bucket[pol].sum / bucket[pol].count : null;
      }
      const cpcbDay = computeCpcbAqi(pols, { strictCpcb: false });
      if (cpcbDay.aqi !== null) {
        pastDailyHistory.push({ Date: d, ...pols, AQI: Number(cpcbDay.aqi) });
      }
    }

    // Extract 48-hour weather forecast points (every 6h from current time onward)
    const curTimeStr = String(curW.time || '');
    const hwTimes = hourlyW.time || [];
    const weather48hSteps = [];
    if (hwTimes.length) {
      let startIdx = hwTimes.findIndex((ts) => ts >= curTimeStr.slice(0, 13));
      if (startIdx === -1) startIdx = 0;
      for (let offset = 0; offset <= 48; offset += 6) {
        const idx = startIdx + offset;
        if (idx < hwTimes.length) {
          const tVal = hourlyW.temperature_2m?.[idx];
          const hVal = hourlyW.relative_humidity_2m?.[idx];
          const wVal = hourlyW.wind_speed_10m?.[idx];
          const rVal = hourlyW.precipitation?.[idx];
          const pVal = hourlyW.surface_pressure?.[idx];
          const stag = Number((((Number(hVal ?? 60) / 100) / (Number(wVal ?? 8) + 1))).toFixed(3));
          weather48hSteps.push({
            forecast_hour: offset,
            timestamp: hwTimes[idx],
            temperature: tVal === null || tVal === undefined ? null : Number(Number(tVal).toFixed(1)),
            humidity: hVal === null || hVal === undefined ? null : Math.round(Number(hVal)),
            wind_speed: wVal === null || wVal === undefined ? null : Number(Number(wVal).toFixed(1)),
            rainfall: rVal === null || rVal === undefined ? null : Number(Number(rVal).toFixed(2)),
            surface_pressure: pVal === null || pVal === undefined ? null : Number(Number(pVal).toFixed(1)),
            stagnation_index: stag,
          });
        }
      }
    }

    const curDateOnly = curTimeStr.slice(0, 10);
    const dailyForecastList = [];
    for (let i = 0; i < (dailyW.time || []).length; i += 1) {
      if (dailyW.time[i] >= curDateOnly) {
        dailyForecastList.push({
          date: dailyW.time[i],
          temperature: dailyW.temperature_2m_mean?.[i],
          humidity: dailyW.relative_humidity_2m_mean?.[i],
          wind_speed: dailyW.wind_speed_10m_mean?.[i],
          rainfall: dailyW.precipitation_sum?.[i],
          surface_pressure: dailyW.surface_pressure_mean?.[i],
        });
      }
    }

    return {
      source: 'open-meteo-live',
      timestamp: curAq.time || curW.time,
      pollutants: {
        'PM2.5': curAq.pm2_5 ?? null,
        PM10: curAq.pm10 ?? null,
        NO2: curAq.nitrogen_dioxide ?? null,
        SO2: curAq.sulphur_dioxide ?? null,
        CO: coMg,
        O3: curAq.ozone ?? null,
        NH3: curAq.ammonia ?? null,
      },
      weather_current: {
        temperature: curW.temperature_2m ?? null,
        humidity: curW.relative_humidity_2m ?? null,
        wind_speed: curW.wind_speed_10m ?? null,
        rainfall: curW.precipitation ?? null,
        surface_pressure: curW.surface_pressure ?? null,
      },
      weather_daily: dailyForecastList.slice(0, 4),
      weather_48h_steps: weather48hSteps,
      past_daily_history: pastDailyHistory,
    };
  } catch {
    return null;
  }
}
