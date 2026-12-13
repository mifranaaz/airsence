import React from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  Car,
  Clock,
  CloudRain,
  Compass,
  Droplets,
  Factory,
  Gauge,
  Minus,
  ShieldAlert,
  Sparkles,
  Sun,
  Thermometer,
  Wind,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

const POLLUTANT_UNITS = {
  'PM2.5': 'µg/m³',
  PM10: 'µg/m³',
  NO2: 'µg/m³',
  SO2: 'µg/m³',
  CO: 'mg/m³',
  O3: 'µg/m³',
  NH3: 'µg/m³',
};

const TIER_COLORS = {
  Low: '#10b981',
  Elevated: '#f59e0b',
  High: '#f97316',
  Critical: '#ef4444',
};

const SOURCE_ICONS = {
  particulates: ShieldAlert,
  vehicles: Car,
  factories: Factory,
  smog: Sun,
};

export default function OverviewDeck({ currentData, forecastData, loading, clockStr }) {
  if (loading && !currentData) {
    return (
      <div className="glass-card" style={{ minHeight: 560, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
        <span style={{ color: 'var(--text-secondary)' }}>Loading real-time telemetry and 48h weather-driven ML forecasts...</span>
      </div>
    );
  }

  const aqi = currentData?.aqi ?? '—';
  const category = currentData?.category ?? '—';
  const color = currentData?.color ?? '#38bdf8';
  const weather = currentData?.weather || {};
  const f24 = forecastData?.forecast_24h;
  const f48 = forecastData?.forecast_48h;
  const weather48h = forecastData?.weather_48h_steps || [];
  const hazards = currentData?.hazardous_sources?.sources || [];

  const subEntries = Object.entries(currentData?.sub_indices || {});
  const camsCurveData = (forecastData?.cams_48h_curve || []).map((pt) => ({
    hour: `+${pt.forecast_hour}h`,
    camsAqi: pt.cams_aqi,
    pm25: pt.pm25_ug_m3,
  }));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Current AQI Hero Card */}
      <div className="glass-card" style={{ borderColor: `${color}55` }}>
        <div className="card-header">
          <div>
            <div className="card-title">
              <Activity size={17} color={color} />
              <span>{currentData?.city}, {currentData?.state}</span>
            </div>
            <div className="card-subtitle" style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 2 }}>
              <span><Clock size={11} style={{ verticalAlign: 'middle' }} /> Now: {clockStr}</span>
              <span>•</span>
              <span>Reading: <span className="font-mono">{currentData?.observation_timestamp || currentData?.observation_date}</span></span>
              <span>•</span>
              <span className="font-mono">{currentData?.source}</span>
            </div>
          </div>
          <span
            className="badge"
            style={{ background: `${color}22`, color, borderColor: `${color}66` }}
          >
            {category}
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'flex-end', justifyContent: 'space-between', flexWrap: 'wrap', gap: 16, marginBottom: 16 }}>
          <div>
            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
              CPCB Real-Time AQI ({currentData?.latitude?.toFixed?.(2)}°, {currentData?.longitude?.toFixed?.(2)}°)
            </div>
            <div className="aqi-hero-value tabular-nums" style={{ color }}>
              {aqi}
            </div>
            <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginTop: 6 }}>
              Dominant Pollutant: <strong style={{ color: '#f8fafc' }}>{currentData?.dominant_pollutant || 'PM2.5'}</strong>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(125px, 1fr))', gap: 8, flex: '1 1 260px' }}>
            <div className="stat-tile">
              <div className="stat-label"><Thermometer size={12} style={{ verticalAlign: 'middle' }} /> Temperature</div>
              <div className="stat-value font-mono">{weather.temperature ?? '—'} °C</div>
            </div>
            <div className="stat-tile">
              <div className="stat-label"><Droplets size={12} style={{ verticalAlign: 'middle' }} /> Humidity</div>
              <div className="stat-value font-mono">{weather.humidity ?? '—'} %</div>
            </div>
            <div className="stat-tile">
              <div className="stat-label"><Wind size={12} style={{ verticalAlign: 'middle' }} /> Wind Speed</div>
              <div className="stat-value font-mono">{weather.wind_speed ?? '—'} km/h</div>
            </div>
            <div className="stat-tile">
              <div className="stat-label"><CloudRain size={12} style={{ verticalAlign: 'middle' }} /> Rainfall</div>
              <div className="stat-value font-mono">{weather.rainfall ?? 0} mm</div>
            </div>
          </div>
        </div>

        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 8,
            padding: '8px 12px',
            borderRadius: 10,
            background: currentData?.is_stagnant ? 'rgba(249, 115, 22, 0.14)' : 'rgba(56, 189, 248, 0.08)',
            border: `1px solid ${currentData?.is_stagnant ? 'rgba(249, 115, 22, 0.35)' : 'rgba(56, 189, 248, 0.2)'}`,
            fontSize: '0.78rem',
          }}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            {currentData?.is_stagnant ? <AlertTriangle size={14} color="#fb923c" /> : <Compass size={14} color="#38bdf8" />}
            Stagnation Coupling Index: <strong className="font-mono">{currentData?.stagnation_index ?? '—'}</strong>
          </span>
          <span style={{ color: 'var(--text-secondary)' }}>
            {currentData?.is_stagnant ? 'Low wind + high humidity trap active' : 'Normal atmospheric dispersion'}
          </span>
        </div>
      </div>

      {/* 24h & 48h Weather-Driven ML Forecast (XGBoost) */}
      <div className="glass-card">
        <div className="card-header">
          <div className="card-title">
            <Gauge size={16} color="#38bdf8" />
            <span>48h Weather-Driven AQI Forecast (XGBoost)</span>
          </div>
          <span className="badge badge-cyan">Uses Next 48h Weather</span>
        </div>

        <div className="grid-2" style={{ gap: 12, marginBottom: 12 }}>
          <div className="stat-tile" style={{ borderColor: `${f24?.color || '#38bdf8'}55` }}>
            <div className="stat-label">24-Hour Forecast (t+1)</div>
            <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', marginTop: 4 }}>
              <span className="font-display tabular-nums" style={{ fontSize: '2rem', fontWeight: 800, color: f24?.color || '#38bdf8' }}>
                {f24?.aqi ?? '—'}
              </span>
              <span className="badge" style={{ background: `${f24?.color || '#38bdf8'}22`, color: f24?.color || '#38bdf8' }}>
                {f24?.category ?? '—'}
              </span>
            </div>
          </div>

          <div className="stat-tile" style={{ borderColor: `${f48?.color || '#38bdf8'}55` }}>
            <div className="stat-label">48-Hour Forecast (t+2)</div>
            <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', marginTop: 4 }}>
              <span className="font-display tabular-nums" style={{ fontSize: '2rem', fontWeight: 800, color: f48?.color || '#38bdf8' }}>
                {f48?.aqi ?? '—'}
              </span>
              <span className="badge" style={{ background: `${f48?.color || '#38bdf8'}22`, color: f48?.color || '#38bdf8' }}>
                {f48?.category ?? '—'}
              </span>
            </div>
          </div>
        </div>

        {/* 48-Hour Meteorological Forecast Strip */}
        {weather48h.length > 0 && (
          <div style={{ marginBottom: 12 }}>
            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 6 }}>
              48-Hour Forecast Weather Inputs Driving Prediction
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(92px, 1fr))', gap: 6 }}>
              {weather48h.filter((w) => w.forecast_hour % 12 === 0).map((w) => (
                <div key={w.forecast_hour} className="stat-tile" style={{ padding: '7px 9px', fontSize: '0.72rem' }}>
                  <div className="font-mono" style={{ color: '#7dd3fc', fontWeight: 700 }}>+{w.forecast_hour}h</div>
                  <div>{w.temperature}°C • {w.humidity}%</div>
                  <div style={{ color: 'var(--text-secondary)' }}>{w.wind_speed} km/h • {w.rainfall}mm</div>
                </div>
              ))}
            </div>
          </div>
        )}

        {forecastData?.quick_explanation && (
          <div
            style={{
              padding: '10px 12px',
              borderRadius: 10,
              background: 'rgba(168, 85, 247, 0.1)',
              border: '1px solid rgba(168, 85, 247, 0.28)',
              fontSize: '0.81rem',
              lineHeight: 1.45,
              color: '#e9d5ff',
              display: 'flex',
              gap: 8,
              alignItems: 'flex-start',
            }}
          >
            <Sparkles size={15} color="#c084fc" style={{ flexShrink: 0, marginTop: 2 }} />
            <span>{forecastData.quick_explanation}</span>
          </div>
        )}
      </div>

      {/* Why AQI Increased / Decreased & Why It Can Happen */}
      {forecastData?.aqi_change_analysis && (
        <div className="glass-card" style={{ borderColor: 'rgba(56, 189, 248, 0.3)' }}>
          <div className="card-header">
            <div className="card-title">Why AQI Increased / Decreased & Why It Can Happen</div>
            <span className="badge badge-cyan">Causal Meteorology + SHAP</span>
          </div>
          <div className="grid-2" style={{ gap: 12 }}>
            {[
              {
                title: 'Observed Trend (vs Yesterday / 7d Avg)',
                block: forecastData.aqi_change_analysis.observed_change,
                dir: forecastData.aqi_change_analysis.observed_change?.direction,
              },
              {
                title: 'Next 24–48h Outlook (Why It Can Change)',
                block: forecastData.aqi_change_analysis.forecast_change,
                dir: forecastData.aqi_change_analysis.forecast_change?.direction,
              },
            ].map(({ title, block, dir }, idx) => {
              const isUp = dir === 'increased' || dir === 'increase';
              const isDown = dir === 'decreased' || dir === 'decrease';
              const dColor = isUp ? '#f97316' : (isDown ? '#10b981' : '#38bdf8');
              const DirIcon = isUp ? ArrowUpRight : (isDown ? ArrowDownRight : Minus);
              return (
                <div key={idx} className="stat-tile" style={{ borderColor: `${dColor}44` }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
                    <span className="stat-label" style={{ marginBottom: 0 }}>{title}</span>
                    <DirIcon size={16} color={dColor} />
                  </div>
                  <div style={{ fontSize: '0.84rem', fontWeight: 700, color: dColor, marginBottom: 8 }}>
                    {block?.headline}
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
                    {(block?.reasons || []).map((r, rIdx) => (
                      <div key={rIdx} style={{ fontSize: '0.76rem', lineHeight: 1.42 }}>
                        <strong style={{ color: '#f1f5f9' }}>{r.factor}</strong>{' '}
                        <span style={{ color: '#7dd3fc' }}>({r.impact})</span>: {r.why}
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Hazardous Components: Factories, Vehicles & Air Impurities */}
      {hazards.length > 0 && (
        <div className="glass-card">
          <div className="card-header">
            <div className="card-title">Hazardous Components & Pollution Sources (Factories, Vehicles & Air Impurities)</div>
            <span className="card-subtitle">Primary hazard: {currentData?.hazardous_sources?.primary_hazard}</span>
          </div>
          <div className="grid-2" style={{ gap: 10 }}>
            {hazards.map((h) => {
              const Icon = SOURCE_ICONS[h.id] || ShieldAlert;
              const tColor = TIER_COLORS[h.risk_tier] || '#38bdf8';
              return (
                <div key={h.id} className="stat-tile" style={{ borderColor: `${tColor}44` }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                    <span style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600, fontSize: '0.84rem' }}>
                      <Icon size={15} color={tColor} />
                      {h.title}
                    </span>
                    <span className="badge" style={{ background: `${tColor}20`, color: tColor, borderColor: `${tColor}55` }}>
                      {h.risk_tier}
                    </span>
                  </div>
                  <div className="font-mono" style={{ fontSize: '0.76rem', color: '#e2e8f0', marginBottom: 4 }}>{h.pollutants}</div>
                  <div style={{ fontSize: '0.74rem', color: 'var(--text-secondary)', lineHeight: 1.4 }}>{h.action}</div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Sub-Indices & CAMS 48h Trajectory */}
      <div className="glass-card">
        <div className="card-header">
          <div className="card-title">CPCB Pollutant Sub-Indices & CAMS 48h Trajectory</div>
          <span className="card-subtitle">NetCDF 6-hourly surface particulate projection</span>
        </div>

        <div className="grid-2" style={{ gap: 18 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
            {subEntries.map(([pol, subVal]) => {
              const rawVal = currentData?.pollutants?.[pol];
              const pct = subVal ? Math.min(100, (subVal / 400) * 100) : 0;
              const isDom = currentData?.dominant_pollutant === pol;
              return (
                <div key={pol}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: 3 }}>
                    <span>
                      <strong style={{ color: isDom ? '#38bdf8' : '#f1f5f9' }}>{pol}</strong>
                      {isDom && <span style={{ color: '#38bdf8', marginLeft: 6, fontSize: '0.68rem' }}>DOMINANT</span>}
                    </span>
                    <span className="font-mono" style={{ color: 'var(--text-secondary)' }}>
                      {rawVal !== null && rawVal !== undefined ? `${rawVal} ${POLLUTANT_UNITS[pol] || ''}` : 'N/A'} → Sub-Index: <strong style={{ color: '#f8fafc' }}>{subVal ?? '—'}</strong>
                    </span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${pct}%`,
                        background: isDom ? 'linear-gradient(90deg, #38bdf8, #a855f7)' : '#64748b',
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div style={{ minHeight: 220 }}>
            <ResponsiveContainer width="100%" height={220}>
              <AreaChart data={camsCurveData} margin={{ top: 10, right: 10, left: -16, bottom: 0 }}>
                <defs>
                  <linearGradient id="camsGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.45} />
                    <stop offset="95%" stopColor="#38bdf8" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="hour" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    border: '1px solid rgba(56,189,248,0.35)',
                    borderRadius: 10,
                    fontSize: 12,
                  }}
                />
                {f24?.aqi && (
                  <ReferenceLine y={f24.aqi} stroke="#a855f7" strokeDasharray="4 4" label={{ value: `ML 24h: ${f24.aqi}`, fill: '#d8b4fe', fontSize: 10 }} />
                )}
                <Area type="monotone" dataKey="camsAqi" name="CAMS Surface AQI" stroke="#38bdf8" strokeWidth={2.2} fill="url(#camsGrad)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
