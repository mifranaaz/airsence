export const CPCB_AQI_POLLUTANTS = ['PM2.5', 'PM10', 'NO2', 'NH3', 'CO', 'SO2', 'O3'];

export const CPCB_CATEGORY_META = {
  Good: { min: 0, max: 50, color: '#10b981', impact: 'Minimal impact' },
  Satisfactory: { min: 51, max: 100, color: '#84cc16', impact: 'Minor breathing discomfort to sensitive people' },
  Moderate: { min: 101, max: 200, color: '#f59e0b', impact: 'Breathing discomfort to people with lung, asthma, and heart diseases' },
  Poor: { min: 201, max: 300, color: '#f97316', impact: 'Breathing discomfort to most people on prolonged exposure' },
  'Very Poor': { min: 301, max: 400, color: '#ef4444', impact: 'Respiratory illness on prolonged exposure' },
  Severe: { min: 401, max: 1000, color: '#a855f7', impact: 'Affects healthy people and seriously impacts those with existing diseases' },
};

const CPCB_BREAKPOINTS = {
  'PM2.5': [[0, 30, 0, 50], [30, 60, 50, 100], [60, 90, 100, 200], [90, 120, 200, 300], [120, 250, 300, 400], [250, 380, 400, 500]],
  PM10: [[0, 50, 0, 50], [50, 100, 50, 100], [100, 250, 100, 200], [250, 350, 200, 300], [350, 430, 300, 400], [430, 510, 400, 500]],
  NO2: [[0, 40, 0, 50], [40, 80, 50, 100], [80, 180, 100, 200], [180, 280, 200, 300], [280, 400, 300, 400], [400, 520, 400, 500]],
  O3: [[0, 50, 0, 50], [50, 100, 50, 100], [100, 168, 100, 200], [168, 208, 200, 300], [208, 748, 300, 400], [748, 948, 400, 500]],
  CO: [[0, 1.0, 0, 50], [1.0, 2.0, 50, 100], [2.0, 10.0, 100, 200], [10.0, 17.0, 200, 300], [17.0, 34.0, 300, 400], [34.0, 51.0, 400, 500]],
  SO2: [[0, 40, 0, 50], [40, 80, 50, 100], [80, 380, 100, 200], [380, 800, 200, 300], [800, 1600, 300, 400], [1600, 2400, 400, 500]],
  NH3: [[0, 200, 0, 50], [200, 400, 50, 100], [400, 800, 100, 200], [800, 1200, 200, 300], [1200, 1800, 300, 400], [1800, 2400, 400, 500]],
};

export function computeSubIndex(pollutant, concentration) {
  if (concentration === null || concentration === undefined || Number.isNaN(Number(concentration))) return null;
  const val = Number(concentration);
  if (val < 0) return null;
  const table = CPCB_BREAKPOINTS[pollutant];
  if (!table) return null;
  for (const [bpLo, bpHi, iLo, iHi] of table) {
    if (val <= bpHi) {
      return Number((((iHi - iLo) / (bpHi - bpLo)) * (val - bpLo) + iLo).toFixed(2));
    }
  }
  const [bpLo, bpHi, iLo, iHi] = table[table.length - 1];
  return Number((((iHi - iLo) / (bpHi - bpLo)) * (val - bpLo) + iLo).toFixed(2));
}

export function assignAqiCategory(aqiValue) {
  if (aqiValue === null || aqiValue === undefined || Number.isNaN(Number(aqiValue))) return null;
  const val = Number(aqiValue);
  if (val <= 50) return 'Good';
  if (val <= 100) return 'Satisfactory';
  if (val <= 200) return 'Moderate';
  if (val <= 300) return 'Poor';
  if (val <= 400) return 'Very Poor';
  return 'Severe';
}

export function computeCpcbAqi(pollutants, { strictCpcb = false, cap500 = false } = {}) {
  const subIndices = {};
  const validSubs = {};
  for (const pol of CPCB_AQI_POLLUTANTS) {
    const sub = computeSubIndex(pol, pollutants?.[pol]);
    subIndices[pol] = sub;
    if (sub !== null) validSubs[pol] = sub;
  }
  const validKeys = Object.keys(validSubs);
  const hasPm = 'PM2.5' in validSubs || 'PM10' in validSubs;
  const cpcbCriteriaMet = hasPm && validKeys.length >= 3;

  if (validKeys.length === 0 || (strictCpcb && !cpcbCriteriaMet)) {
    return {
      aqi: null,
      category: null,
      color: '#64748b',
      impact: 'Insufficient pollutant readings',
      dominant_pollutant: null,
      sub_indices: subIndices,
      valid_pollutant_count: validKeys.length,
      cpcb_criteria_met: cpcbCriteriaMet,
    };
  }

  let dominant = validKeys[0];
  for (const k of validKeys) {
    if (validSubs[k] > validSubs[dominant]) dominant = k;
  }
  const rawAqi = validSubs[dominant];
  const finalAqi = Math.round(cap500 ? Math.min(rawAqi, 500) : rawAqi);
  const category = assignAqiCategory(finalAqi) || 'Moderate';
  const meta = CPCB_CATEGORY_META[category];

  return {
    aqi: finalAqi,
    category,
    color: meta.color,
    impact: meta.impact,
    dominant_pollutant: dominant,
    sub_indices: subIndices,
    valid_pollutant_count: validKeys.length,
    cpcb_criteria_met: cpcbCriteriaMet,
  };
}
