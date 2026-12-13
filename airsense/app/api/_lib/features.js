export const FEATURE_COLUMNS = [
  'aqi_t', 'pm25_t', 'pm10_t', 'no2_t', 'co_t', 'so2_t', 'o3_t',
  'aqi_lag_1', 'aqi_lag_2', 'aqi_lag_3', 'aqi_lag_7',
  'pm25_lag_1', 'pm25_lag_2', 'pm25_lag_3', 'pm25_lag_7',
  'aqi_roll_mean_3', 'aqi_roll_mean_7', 'aqi_roll_std_7',
  'pm25_roll_mean_3', 'pm25_roll_mean_7',
  'aqi_delta_1d', 'pm25_delta_1d',
  'month', 'day_of_week', 'day_of_year', 'month_sin', 'month_cos', 'is_weekend',
  'season_code', 'festival_flag', 'crop_burning_flag',
  'temperature', 'humidity', 'wind_speed', 'rainfall', 'surface_pressure',
  'low_wind_high_humidity', 'stagnation_flag', 'rain_washout_flag', 'temp_humidity_index',
  'latitude', 'longitude', 'is_north_india', 'region_code',
];

export const REGION_MAP = { North: 0, South: 1, West: 2, East: 3, Central: 4, Northeast: 5 };
export const SEASON_MAP = { Winter: 0, Summer: 1, Monsoon: 2, 'Post-Monsoon': 3 };

export const HUMAN_FEATURE_NAMES = {
  aqi_t: "today's AQI",
  pm25_t: "today's PM2.5 concentration",
  pm10_t: "today's PM10 concentration",
  no2_t: "today's NO2 level",
  co_t: "today's CO level",
  so2_t: "today's SO2 level",
  o3_t: "today's Ozone level",
  aqi_lag_1: "yesterday's AQI",
  aqi_lag_2: 'AQI 2 days ago',
  aqi_lag_3: 'AQI 3 days ago',
  aqi_lag_7: 'AQI 7 days ago',
  pm25_lag_1: "yesterday's PM2.5",
  pm25_lag_2: 'PM2.5 2 days ago',
  pm25_lag_3: 'PM2.5 3 days ago',
  pm25_lag_7: 'PM2.5 7 days ago',
  aqi_roll_mean_3: '3-day average AQI',
  aqi_roll_mean_7: '7-day average AQI',
  aqi_roll_std_7: '7-day AQI volatility',
  pm25_roll_mean_3: '3-day average PM2.5',
  pm25_roll_mean_7: '7-day average PM2.5',
  aqi_delta_1d: '24-hour AQI momentum',
  pm25_delta_1d: '24-hour PM2.5 change',
  month: 'calendar month',
  day_of_week: 'day of week',
  day_of_year: 'day of year',
  month_sin: 'seasonal cycle (sin)',
  month_cos: 'seasonal cycle (cos)',
  is_weekend: 'weekend traffic effect',
  season_code: 'meteorological season',
  festival_flag: 'Diwali festival period',
  crop_burning_flag: 'North India stubble-burning season',
  temperature: 'ambient temperature',
  humidity: 'relative humidity',
  wind_speed: 'wind speed',
  rainfall: 'daily rainfall',
  surface_pressure: 'surface pressure',
  low_wind_high_humidity: 'low wind combined with high humidity',
  stagnation_flag: 'stagnant atmospheric inversion',
  rain_washout_flag: 'wet deposition from rainfall',
  temp_humidity_index: 'temperature-humidity coupling',
  latitude: 'city latitude',
  longitude: 'city longitude',
  is_north_india: 'Indo-Gangetic plain location',
  region_code: 'geographic region',
};

const DIWALI_TIMESTAMPS = [
  '2015-11-11', '2016-10-30', '2017-10-19', '2018-11-07', '2019-10-27',
  '2020-11-14', '2021-11-04', '2022-10-24', '2023-11-12', '2024-11-01',
  '2025-10-20', '2026-11-08', '2027-10-29',
].map((d) => Date.parse(`${d}T00:00:00Z`));

function seasonFromMonth(month) {
  if (month === 12 || month === 1 || month === 2) return 'Winter';
  if (month >= 3 && month <= 5) return 'Summer';
  if (month >= 6 && month <= 9) return 'Monsoon';
  return 'Post-Monsoon';
}

export function buildSingleFeatureVector({
  dateStr,
  currentPollutants,
  currentAqi,
  weatherNow,
  recentHistory,
  locationMeta,
}) {
  const histAqis = recentHistory.filter((r) => r.AQI !== null && r.AQI !== undefined).map((r) => Number(r.AQI));
  const histPm25 = recentHistory.filter((r) => r['PM2.5'] !== null && r['PM2.5'] !== undefined).map((r) => Number(r['PM2.5']));

  const lag = (arr, k, fallback) => (arr.length >= k ? arr[arr.length - k] : (arr.length ? arr[0] : fallback));

  const pm25Now = Number(currentPollutants?.['PM2.5'] ?? lag(histPm25, 1, 50.0));
  const pm10Now = Number(currentPollutants?.PM10 ?? pm25Now * 1.6);
  const no2Now = Number(currentPollutants?.NO2 ?? 25.0);
  const coNow = Number(currentPollutants?.CO ?? 0.9);
  const so2Now = Number(currentPollutants?.SO2 ?? 10.0);
  const o3Now = Number(currentPollutants?.O3 ?? 32.0);

  const aqiSeq = [...histAqis.slice(-7), Number(currentAqi)];
  const pm25Seq = [...histPm25.slice(-7), pm25Now];

  const aqiLag1 = lag(histAqis, 1, Number(currentAqi));
  const pm25Lag1 = lag(histPm25, 1, pm25Now);

  const mean = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
  const stdSample = (arr) => {
    if (arr.length <= 1) return 0;
    const m = mean(arr);
    return Math.sqrt(arr.reduce((acc, v) => acc + (v - m) ** 2, 0) / (arr.length - 1));
  };

  const dt = new Date(`${String(dateStr).slice(0, 10)}T00:00:00Z`);
  const month = dt.getUTCMonth() + 1;
  const jsDay = dt.getUTCDay();
  const dayOfWeek = (jsDay + 6) % 7; // Python Monday=0..Sunday=6
  const startOfYear = Date.UTC(dt.getUTCFullYear(), 0, 0);
  const dayOfYear = Math.floor((dt.getTime() - startOfYear) / 86400000);
  const season = seasonFromMonth(month);
  const seasonCode = SEASON_MAP[season] ?? 0;

  let festivalFlag = 0;
  for (const dMs of DIWALI_TIMESTAMPS) {
    const diffDays = (dt.getTime() - dMs) / 86400000;
    if (diffDays >= -2 && diffDays <= 4) {
      festivalFlag = 1;
      break;
    }
  }

  const isNorth = Number(locationMeta?.is_north_india ?? 0);
  const cropBurningFlag = (month === 10 || month === 11) && isNorth === 1 ? 1 : 0;

  const temp = Number(weatherNow?.temperature ?? 25.0);
  const hum = Number(weatherNow?.humidity ?? 60.0);
  const wind = Number(weatherNow?.wind_speed ?? 8.0);
  const rain = Number(weatherNow?.rainfall ?? 0.0);
  const pres = Number(weatherNow?.surface_pressure ?? 1012.0);

  const featureMap = {
    aqi_t: Number(currentAqi),
    pm25_t: pm25Now,
    pm10_t: pm10Now,
    no2_t: no2Now,
    co_t: coNow,
    so2_t: so2Now,
    o3_t: o3Now,
    aqi_lag_1: aqiLag1,
    aqi_lag_2: lag(histAqis, 2, aqiLag1),
    aqi_lag_3: lag(histAqis, 3, aqiLag1),
    aqi_lag_7: lag(histAqis, 7, aqiLag1),
    pm25_lag_1: pm25Lag1,
    pm25_lag_2: lag(histPm25, 2, pm25Lag1),
    pm25_lag_3: lag(histPm25, 3, pm25Lag1),
    pm25_lag_7: lag(histPm25, 7, pm25Lag1),
    aqi_roll_mean_3: mean(aqiSeq.slice(-3)),
    aqi_roll_mean_7: mean(aqiSeq.slice(-7)),
    aqi_roll_std_7: stdSample(aqiSeq.slice(-7)),
    pm25_roll_mean_3: mean(pm25Seq.slice(-3)),
    pm25_roll_mean_7: mean(pm25Seq.slice(-7)),
    aqi_delta_1d: Number(currentAqi) - aqiLag1,
    pm25_delta_1d: pm25Now - pm25Lag1,
    month,
    day_of_week: dayOfWeek,
    day_of_year: dayOfYear,
    month_sin: Math.sin((2.0 * Math.PI * month) / 12.0),
    month_cos: Math.cos((2.0 * Math.PI * month) / 12.0),
    is_weekend: dayOfWeek >= 5 ? 1 : 0,
    season_code: seasonCode,
    festival_flag: festivalFlag,
    crop_burning_flag: cropBurningFlag,
    temperature: temp,
    humidity: hum,
    wind_speed: wind,
    rainfall: rain,
    surface_pressure: pres,
    low_wind_high_humidity: (hum / 100.0) / (Math.max(wind, 0.0) + 1.0),
    stagnation_flag: wind < 8.0 && hum > 70.0 ? 1 : 0,
    rain_washout_flag: rain >= 2.0 ? 1 : 0,
    temp_humidity_index: temp * (hum / 100.0),
    latitude: Number(locationMeta?.lat ?? 22.0),
    longitude: Number(locationMeta?.lon ?? 79.0),
    is_north_india: isNorth,
    region_code: REGION_MAP[locationMeta?.region] ?? 4,
  };

  return {
    featureMap,
    vector: FEATURE_COLUMNS.map((c) => featureMap[c]),
  };
}
