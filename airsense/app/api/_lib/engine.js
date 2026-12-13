import { analyzeHazardousSources, getHealthAdvisory } from './advisory.js';
import { assignAqiCategory, computeCpcbAqi, CPCB_CATEGORY_META } from './aqi.js';
import { getCamsGridPayload, getCoordsCamsSeries } from './cams.js';
import { loadBundle } from './data.js';
import { analyzeAqiChangeReasons, explainSinglePrediction } from './explain.js';
import { buildSingleFeatureVector } from './features.js';
import { predictXGB } from './tree_shap.js';
import { fetchLiveWeatherAndAqByCoords, geocodeLocation, resolveLocation } from './weather_live.js';

export function sendJson(res, status, data) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json');
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.end(JSON.stringify(data));
}

export async function buildCurrentState({ city = 'Delhi', source = 'auto', lat = null, lon = null, state = null, country = null }) {
  const loc = await resolveLocation(city, { lat, lon, state, country });
  if (!loc) return null;

  const bundle = loadBundle('cities_summary.json');
  const history = loc.is_dataset_city ? [...(bundle.recent_14d[loc.name] || [])] : [];
  const latestDb = history.length ? history[history.length - 1] : {};

  const camsSeries = getCoordsCamsSeries(loc.lat, loc.lon);
  const camsNow = camsSeries[0];

  const liveData = (source === 'auto' || source === 'live') ? await fetchLiveWeatherAndAqByCoords(loc.lat, loc.lon) : null;

  let pollutants;
  let weatherNow;
  let weatherForecast = [];
  let weather48hSteps = [];
  let obsTimestamp;
  let obsDate;
  let resolvedSource;
  let resolvedHistory = history;

  if (liveData) {
    pollutants = liveData.pollutants;
    weatherNow = liveData.weather_current;
    weatherForecast = liveData.weather_daily;
    weather48hSteps = liveData.weather_48h_steps || [];
    obsTimestamp = String(liveData.timestamp);
    obsDate = obsTimestamp.slice(0, 10);
    resolvedSource = 'open-meteo-live';
    if (!resolvedHistory.length && liveData.past_daily_history?.length) {
      resolvedHistory = liveData.past_daily_history;
    }
  } else if (source === 'historical' && latestDb.Date) {
    pollutants = {
      'PM2.5': latestDb['PM2.5'], PM10: latestDb.PM10, NO2: latestDb.NO2,
      NH3: latestDb.NH3, CO: latestDb.CO, SO2: latestDb.SO2, O3: latestDb.O3,
    };
    weatherNow = {
      temperature: latestDb.temperature, humidity: latestDb.humidity,
      wind_speed: latestDb.wind_speed, rainfall: latestDb.rainfall, surface_pressure: latestDb.surface_pressure,
    };
    obsDate = String(latestDb.Date);
    obsTimestamp = `${obsDate}T12:00`;
    resolvedSource = 'sqlite-historical';
  } else {
    pollutants = {
      'PM2.5': camsNow.pm25_ug_m3,
      PM10: camsNow.pm10_ug_m3,
      NO2: latestDb.NO2 ?? 24.0,
      NH3: latestDb.NH3 ?? 16.0,
      CO: latestDb.CO ?? 0.85,
      SO2: latestDb.SO2 ?? 10.0,
      O3: latestDb.O3 ?? 32.0,
    };
    weatherNow = {
      temperature: latestDb.temperature ?? 24.0,
      humidity: latestDb.humidity ?? 58.0,
      wind_speed: latestDb.wind_speed ?? 7.5,
      rainfall: latestDb.rainfall ?? 0.0,
      surface_pressure: latestDb.surface_pressure ?? 1013.0,
    };
    obsTimestamp = camsNow.timestamp_utc;
    obsDate = obsTimestamp.slice(0, 10);
    resolvedSource = `cams-${camsNow.cams_scope}-netcdf`;
  }

  let cpcb = computeCpcbAqi(pollutants, { strictCpcb: false });
  if (cpcb.aqi === null && latestDb.AQI !== undefined) {
    const fbAqi = Number(latestDb.AQI);
    const cat = assignAqiCategory(fbAqi) || 'Moderate';
    cpcb = {
      aqi: fbAqi,
      category: cat,
      color: CPCB_CATEGORY_META[cat].color,
      impact: CPCB_CATEGORY_META[cat].impact,
      dominant_pollutant: 'PM2.5',
      sub_indices: {},
      valid_pollutant_count: 0,
      cpcb_criteria_met: false,
    };
  }

  if (!resolvedHistory.length) {
    resolvedHistory = [{ Date: obsDate, AQI: cpcb.aqi, 'PM2.5': pollutants['PM2.5'] ?? 40.0, ...weatherNow }];
  }

  const wind = Number(weatherNow.wind_speed ?? 8.0);
  const hum = Number(weatherNow.humidity ?? 60.0);
  const stagnationIndex = Number(((hum / 100.0) / (wind + 1.0)).toFixed(3));
  const roundMap = (obj) => Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, v === null || v === undefined ? null : Number(Number(v).toFixed(2))]));

  return {
    city: loc.name,
    meta: loc,
    source: resolvedSource,
    observation_date: obsDate,
    observation_timestamp: obsTimestamp,
    pollutants: roundMap(pollutants),
    cpcb,
    weather: roundMap(weatherNow),
    weather_forecast: weatherForecast,
    weather_48h_steps: weather48hSteps,
    stagnation_index: stagnationIndex,
    is_stagnant: wind < 8.0 && hum > 70.0,
    hazardous_sources: analyzeHazardousSources(pollutants),
    cams_snapshot: camsNow,
    cams_series: camsSeries,
    recent_history: resolvedHistory,
  };
}

export function predictXGBForState(st) {
  const xgbT1 = loadBundle('xgb_t1.json');
  const xgbT2 = loadBundle('xgb_t2.json');
  const currentAqi = Number(st.cpcb.aqi);
  const wDaily = st.weather_forecast || [];
  const weather24h = wDaily.length > 1 ? wDaily[1] : st.weather;
  const weather48h = wDaily.length > 2 ? wDaily[2] : weather24h;

  const f24 = buildSingleFeatureVector({
    dateStr: st.observation_date,
    currentPollutants: st.pollutants,
    currentAqi,
    weatherNow: weather24h,
    recentHistory: st.recent_history,
    locationMeta: st.meta,
  });
  const f48 = buildSingleFeatureVector({
    dateStr: st.observation_date,
    currentPollutants: st.pollutants,
    currentAqi,
    weatherNow: weather48h,
    recentHistory: st.recent_history,
    locationMeta: st.meta,
  });

  const pred24 = Math.min(Math.max(predictXGB(xgbT1, f24.vector), 0), 750);
  const pred48 = Math.min(Math.max(predictXGB(xgbT2, f48.vector), 0), 750);
  const cat24 = assignAqiCategory(pred24) || 'Moderate';
  const cat48 = assignAqiCategory(pred48) || 'Moderate';

  return {
    xgbT1,
    xgbT2,
    f24,
    f48,
    weather24h,
    weather48h,
    forecast24h: { aqi: Number(pred24.toFixed(1)), category: cat24, color: CPCB_CATEGORY_META[cat24].color },
    forecast48h: { aqi: Number(pred48.toFixed(1)), category: cat48, color: CPCB_CATEGORY_META[cat48].color },
  };
}

export { getCamsGridPayload, geocodeLocation, getHealthAdvisory, explainSinglePrediction, analyzeAqiChangeReasons };
