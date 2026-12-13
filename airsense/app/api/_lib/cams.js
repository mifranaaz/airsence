import { loadBundle } from './data.js';

export function isInsideIndiaGrid(lat, lon) {
  return lat >= 4.4 && lat <= 39.9 && lon >= 66.4 && lon <= 99.6;
}

function bilinearSample(grid, lats, lons, lat, lon) {
  let normLon = lon;
  if (normLon < 0 && lons[0] >= -180 && lons[lons.length - 1] > 180) {
    normLon = ((normLon % 360) + 360) % 360;
  }
  const latC = Math.min(Math.max(lat, lats[0]), lats[lats.length - 1]);
  const lonC = Math.min(Math.max(normLon, lons[0]), lons[lons.length - 1]);

  let i1 = lats.findIndex((v) => v >= latC);
  if (i1 === -1) i1 = lats.length - 1;
  const i0 = Math.max(0, i1 - 1);

  let j1 = lons.findIndex((v) => v >= lonC);
  if (j1 === -1) j1 = lons.length - 1;
  const j0 = Math.max(0, j1 - 1);

  const wy = i1 === i0 ? 0 : (latC - lats[i0]) / (lats[i1] - lats[i0]);
  const wx = j1 === j0 ? 0 : (lonC - lons[j0]) / (lons[j1] - lons[j0]);

  return (
    grid[i0][j0] * (1 - wy) * (1 - wx) +
    grid[i0][j1] * (1 - wy) * wx +
    grid[i1][j0] * wy * (1 - wx) +
    grid[i1][j1] * wy * wx
  );
}

export function getCoordsCamsSeries(lat, lon, scope = null) {
  const resolvedScope = scope || (isInsideIndiaGrid(lat, lon) ? 'india' : 'global');
  const ds = loadBundle(resolvedScope === 'india' ? 'cams_india.json' : 'cams_global.json');
  return ds.forecast_hours.map((hour, idx) => ({
    step_index: idx,
    forecast_hour: Number(hour),
    timestamp_utc: ds.timestamps[idx],
    pm25_ug_m3: Number(bilinearSample(ds.pm25[idx], ds.lats, ds.lons, lat, lon).toFixed(2)),
    pm10_ug_m3: Number(bilinearSample(ds.pm10[idx], ds.lats, ds.lons, lat, lon).toFixed(2)),
    cams_scope: resolvedScope,
  }));
}

export function getCamsGridPayload(scope = 'india', stepIndex = 0) {
  const ds = loadBundle(scope === 'india' ? 'cams_india.json' : 'cams_global.json');
  const nSteps = ds.forecast_hours.length;
  const step = Math.min(Math.max(Number(stepIndex) || 0, 0), nSteps - 1);
  const pm25Slice = ds.pm25[step];
  const pm10Slice = ds.pm10[step];

  const points = [];
  let min25 = Infinity;
  let max25 = -Infinity;
  let sum25 = 0;
  let max10 = -Infinity;

  for (let i = 0; i < ds.lats.length; i += 1) {
    for (let j = 0; j < ds.lons.length; j += 1) {
      const v25 = pm25Slice[i][j];
      const v10 = pm10Slice[i][j];
      if (v25 < min25) min25 = v25;
      if (v25 > max25) max25 = v25;
      if (v10 > max10) max10 = v10;
      sum25 += v25;
      points.push({
        lat: Number(ds.lats[i].toFixed(2)),
        lon: Number(ds.lons[j].toFixed(2)),
        pm25: Number(v25.toFixed(2)),
        pm10: Number(v10.toFixed(2)),
      });
    }
  }

  return {
    scope,
    title: ds.title,
    step_index: step,
    forecast_hour: ds.forecast_hours[step],
    timestamp_utc: ds.timestamps[step],
    available_steps: ds.forecast_hours.map((h, k) => ({
      step_index: k,
      forecast_hour: h,
      timestamp_utc: ds.timestamps[k],
    })),
    stats: {
      pm25_min: Number(min25.toFixed(2)),
      pm25_mean: Number((sum25 / Math.max(points.length, 1)).toFixed(2)),
      pm25_max: Number(max25.toFixed(2)),
      pm10_max: Number(max10.toFixed(2)),
    },
    points,
  };
}
