import { assignAqiCategory } from './aqi.js';
import { FEATURE_COLUMNS, HUMAN_FEATURE_NAMES } from './features.js';
import { treeShapXGB } from './tree_shap.js';

function formatFeatureValue(feat, val) {
  if (['aqi_t', 'aqi_lag_1', 'aqi_lag_2', 'aqi_lag_3', 'aqi_lag_7', 'aqi_roll_mean_3', 'aqi_roll_mean_7'].includes(feat)) {
    return `${val.toFixed(0)}`;
  }
  if (['pm25_t', 'pm10_t', 'pm25_lag_1', 'pm25_roll_mean_3', 'pm25_roll_mean_7'].includes(feat)) {
    return `${val.toFixed(1)} ug/m3`;
  }
  if (feat === 'temperature') return `${val.toFixed(1)} C`;
  if (feat === 'humidity') return `${val.toFixed(0)}%`;
  if (feat === 'wind_speed') return `${val.toFixed(1)} km/h`;
  if (feat === 'rainfall') return `${val.toFixed(1)} mm`;
  if (['festival_flag', 'crop_burning_flag', 'stagnation_flag', 'rain_washout_flag', 'is_weekend', 'is_north_india'].includes(feat)) {
    return val >= 0.5 ? 'active' : 'inactive';
  }
  return val.toFixed(2);
}

export function generatePlainLanguageReason(shapItems, predictedAqi, horizonLabel = 'tomorrow') {
  const pos = shapItems.filter((x) => x.shap_value > 1.5).slice(0, 3);
  const neg = shapItems.filter((x) => x.shap_value < -1.5).slice(0, 2);
  const category = assignAqiCategory(predictedAqi) || 'Moderate';

  const phrase = (item) => {
    const label = HUMAN_FEATURE_NAMES[item.feature] || item.feature;
    return `${label} (${item.value_display})`;
  };

  let sentence;
  if (pos.length > 0) {
    let upStr = pos.slice(0, 2).map(phrase).join(' and ');
    if (pos.length > 2) upStr += `, along with ${phrase(pos[2])}`;
    sentence = `Elevated ${upStr} pushed ${horizonLabel}'s forecast up toward ${predictedAqi.toFixed(0)} (${category})`;
  } else {
    sentence = `Moderate baseline pollutant persistence places ${horizonLabel}'s forecast at ${predictedAqi.toFixed(0)} (${category})`;
  }

  if (neg.length > 0) {
    sentence += `, partially offset by ${neg.map(phrase).join(' and ')}.`;
  } else {
    sentence += '.';
  }
  return sentence;
}

export function explainSinglePrediction(modelJson, featureVec, predictedAqi, horizonLabel = 'tomorrow', topK = 10) {
  const ts = treeShapXGB(modelJson, featureVec);
  const items = FEATURE_COLUMNS.map((feat, idx) => {
    const sval = ts.shapValues[idx];
    const fval = featureVec[idx];
    return {
      feature: feat,
      label: HUMAN_FEATURE_NAMES[feat] || feat,
      value: Number(fval.toFixed(3)),
      value_display: formatFeatureValue(feat, fval),
      shap_value: Number(sval.toFixed(2)),
      abs_shap: Number(Math.abs(sval).toFixed(2)),
      direction: sval >= 0 ? 'up' : 'down',
    };
  });
  items.sort((a, b) => b.abs_shap - a.abs_shap);

  return {
    base_value: Number(ts.expectedValue.toFixed(2)),
    predicted_aqi: Number(Number(predictedAqi).toFixed(1)),
    narrative: generatePlainLanguageReason(items, predictedAqi, horizonLabel),
    top_drivers: items.slice(0, topK),
    all_drivers_sum: Number(ts.prediction.toFixed(1)),
  };
}

export function analyzeAqiChangeReasons({
  currentAqi,
  forecast24hAqi,
  forecast48hAqi,
  pollutants,
  weatherNow,
  weather24h,
  weather48h,
  recentHistory,
  shapDrivers,
}) {
  const histAqis = recentHistory.filter((r) => r.AQI !== null && r.AQI !== undefined).map((r) => Number(r.AQI));
  const yestAqi = histAqis.length >= 2 && Math.abs(histAqis[histAqis.length - 1] - currentAqi) < 1.0
    ? histAqis[histAqis.length - 2]
    : (histAqis.length ? histAqis[histAqis.length - 1] : currentAqi);
  const avg7Aqi = histAqis.length ? histAqis.slice(-7).reduce((a, b) => a + b, 0) / Math.min(histAqis.length, 7) : currentAqi;

  const deltaYest = Number((currentAqi - yestAqi).toFixed(1));
  const delta7d = Number((currentAqi - avg7Aqi).toFixed(1));

  let obsDir = 'steady';
  let obsHead = `Current AQI is steady (${currentAqi.toFixed(0)}, within ±5 points of yesterday's ${yestAqi.toFixed(0)}).`;
  if (deltaYest >= 5) {
    obsDir = 'increased';
    obsHead = `Current AQI increased by +${deltaYest.toFixed(0)} points vs yesterday (${yestAqi.toFixed(0)} → ${currentAqi.toFixed(0)}).`;
  } else if (deltaYest <= -5) {
    obsDir = 'decreased';
    obsHead = `Current AQI decreased by ${deltaYest.toFixed(0)} points vs yesterday (${yestAqi.toFixed(0)} → ${currentAqi.toFixed(0)}).`;
  }

  const windNow = Number(weatherNow?.wind_speed ?? 8.0);
  const humNow = Number(weatherNow?.humidity ?? 60.0);
  const tempNow = Number(weatherNow?.temperature ?? 24.0);
  const rainNow = Number(weatherNow?.rainfall ?? 0.0);

  const pm25 = Number(pollutants?.['PM2.5'] ?? 0);
  const pm10 = Number(pollutants?.PM10 ?? 0);
  const no2 = Number(pollutants?.NO2 ?? 0);
  const so2 = Number(pollutants?.SO2 ?? 0);
  const co = Number(pollutants?.CO ?? 0);
  const o3 = Number(pollutants?.O3 ?? 0);

  const observedReasons = [];
  if (windNow < 8.0) {
    observedReasons.push({
      factor: 'Weak Surface Winds & Stagnation',
      impact: 'increases AQI',
      why: `Wind speed is low (${windNow.toFixed(1)} km/h), preventing horizontal dispersion so vehicle and factory emissions accumulate near street level.`,
    });
  } else if (windNow >= 14.0) {
    observedReasons.push({
      factor: 'Stronger Atmospheric Ventilation',
      impact: 'decreases AQI',
      why: `Elevated winds (${windNow.toFixed(1)} km/h) actively disperse local particulate plumes and dilute pollutant concentrations.`,
    });
  }

  if (rainNow >= 1.5) {
    observedReasons.push({
      factor: 'Rainfall Wet Deposition',
      impact: 'decreases AQI',
      why: `Recent precipitation (${rainNow.toFixed(1)} mm) washes suspended PM2.5 and coarse dust particles out of the lower atmosphere.`,
    });
  }
  if (humNow >= 70.0) {
    observedReasons.push({
      factor: 'High Humidity Aerosol Growth',
      impact: 'increases AQI',
      why: `High relative humidity (${humNow.toFixed(0)}%) causes fine particulates to absorb moisture, swell, and convert gaseous SO2/NO2 into secondary aerosols.`,
    });
  }
  if (tempNow <= 16.0) {
    observedReasons.push({
      factor: 'Cool Surface Inversion Layer',
      impact: 'increases AQI',
      why: `Cool surface air (${tempNow.toFixed(1)}°C) suppresses vertical convection, capping smoke and exhaust within a shallow boundary layer.`,
    });
  }
  if (no2 >= 40.0 || co >= 1.2) {
    observedReasons.push({
      factor: 'Elevated Vehicular Exhaust Load',
      impact: 'increases AQI',
      why: `Traffic-linked NO2 (${no2.toFixed(1)} µg/m³) and CO (${co.toFixed(2)} mg/m³) indicate heavy tailpipe emissions in congested corridors.`,
    });
  }
  if (so2 >= 30.0) {
    observedReasons.push({
      factor: 'Industrial / Combustion SO2 Plumes',
      impact: 'increases AQI',
      why: `Elevated SO2 (${so2.toFixed(1)} µg/m³) points to fossil-fuel power generation, kilns, or industrial stack emissions.`,
    });
  }
  if (pm25 >= 60.0 || pm10 >= 100.0) {
    observedReasons.push({
      factor: 'Accumulated Fine & Coarse Impurities',
      impact: 'increases AQI',
      why: `Suspended PM2.5 (${pm25.toFixed(1)} µg/m³) and PM10 (${pm10.toFixed(1)} µg/m³) dominate the CPCB sub-index from smoke, soot, and resuspended dust.`,
    });
  }
  if (o3 >= 80.0) {
    observedReasons.push({
      factor: 'Sunlight-Driven Ozone Formation',
      impact: 'increases AQI',
      why: `Elevated O3 (${o3.toFixed(1)} µg/m³) occurs when warm sunlight photochemically reacts with vehicle NOx and VOCs.`,
    });
  }
  if (observedReasons.length === 0) {
    observedReasons.push({
      factor: 'Balanced Dispersion & Moderate Emissions',
      impact: 'stabilizes AQI',
      why: `Current wind (${windNow.toFixed(1)} km/h), humidity (${humNow.toFixed(0)}%), and moderate emissions keep air quality near its 7-day baseline (${avg7Aqi.toFixed(0)}).`,
    });
  }

  const peakFc = Math.abs(forecast48hAqi - currentAqi) > Math.abs(forecast24hAqi - currentAqi) ? forecast48hAqi : forecast24hAqi;
  let fcDir = 'steady';
  let fcHead = `Forecast expects relatively steady AQI (${forecast24hAqi.toFixed(0)} at 24h, ${forecast48hAqi.toFixed(0)} at 48h).`;
  if (peakFc - currentAqi >= 6) {
    fcDir = 'increase';
    fcHead = `Forecast indicates AQI can rise up to ${peakFc.toFixed(0)} (+${(peakFc - currentAqi).toFixed(0)} pts) over the next 24–48 hours.`;
  } else if (peakFc - currentAqi <= -6) {
    fcDir = 'decrease';
    fcHead = `Forecast indicates AQI can improve down to ${peakFc.toFixed(0)} (${(peakFc - currentAqi).toFixed(0)} pts) over the next 24–48 hours.`;
  }

  const wFutWind = Number(weather48h?.wind_speed ?? weather24h?.wind_speed ?? windNow);
  const wFutHum = Number(weather48h?.humidity ?? weather24h?.humidity ?? humNow);
  const wFutRain = Math.max(Number(weather24h?.rainfall ?? 0), Number(weather48h?.rainfall ?? 0));
  const wFutTemp = Number(weather48h?.temperature ?? weather24h?.temperature ?? tempNow);

  const forecastReasons = [];
  if (wFutWind < windNow - 1.5 || wFutWind < 7.5) {
    forecastReasons.push({
      factor: 'Forecasted Wind Slowdown / Calm Trap',
      impact: 'can push AQI higher',
      why: `Forecasted wind (${wFutWind.toFixed(1)} km/h vs current ${windNow.toFixed(1)} km/h) weakens atmospheric mixing, allowing daily traffic and industrial smoke to build up.`,
    });
  } else if (wFutWind > windNow + 2.5 || wFutWind >= 13.0) {
    forecastReasons.push({
      factor: 'Forecasted Wind Strengthening',
      impact: 'can pull AQI lower',
      why: `Wind speed is forecast to strengthen to ${wFutWind.toFixed(1)} km/h, sweeping trapped pollutants away from the urban boundary layer.`,
    });
  }
  if (wFutRain >= 1.5) {
    forecastReasons.push({
      factor: 'Forecasted Rain Washout',
      impact: 'can pull AQI lower',
      why: `Up to ${wFutRain.toFixed(1)} mm of forecasted rainfall can scrub fine particulates and road dust from the air.`,
    });
  }
  if (wFutHum >= 72.0) {
    forecastReasons.push({
      factor: 'Forecasted High Moisture & Haze',
      impact: 'can push AQI higher',
      why: `Forecasted humidity (${wFutHum.toFixed(0)}%) slows dispersion and promotes secondary haze formation when paired with morning/evening emissions.`,
    });
  }
  if (wFutTemp < tempNow - 2.0 || wFutTemp <= 15.0) {
    forecastReasons.push({
      factor: 'Overnight / Cooler Boundary Layer Compression',
      impact: 'can push AQI higher',
      why: `Cooler forecasted temperatures (${wFutTemp.toFixed(1)}°C) lower the mixing ceiling, concentrating emissions closer to breathing height.`,
    });
  }

  if (shapDrivers?.length) {
    const topUp = shapDrivers.find((d) => d.shap_value > 2.0);
    const topDn = shapDrivers.find((d) => d.shap_value < -2.0);
    if (topUp) {
      forecastReasons.push({
        factor: `ML Feature Persistence (${topUp.label})`,
        impact: `+${topUp.shap_value.toFixed(1)} AQI (SHAP)`,
        why: `Multi-day pollutant carryover (${topUp.value_display}) strongly sustains elevated baseline AQI unless disrupted by wind or rain.`,
      });
    }
    if (topDn) {
      forecastReasons.push({
        factor: `ML Mitigating Driver (${topDn.label})`,
        impact: `${topDn.shap_value.toFixed(1)} AQI (SHAP)`,
        why: `Favorable ${topDn.label} (${topDn.value_display}) acts as a downward force on the predicted AQI.`,
      });
    }
  }

  return {
    observed_change: {
      yesterday_aqi: Number(yestAqi.toFixed(1)),
      avg_7d_aqi: Number(avg7Aqi.toFixed(1)),
      delta_vs_yesterday: deltaYest,
      delta_vs_7d_avg: delta7d,
      direction: obsDir,
      headline: obsHead,
      reasons: observedReasons.slice(0, 4),
    },
    forecast_change: {
      delta_24h: Number((forecast24hAqi - currentAqi).toFixed(1)),
      delta_48h: Number((forecast48hAqi - currentAqi).toFixed(1)),
      direction: fcDir,
      headline: fcHead,
      reasons: forecastReasons.slice(0, 4),
    },
  };
}
