import React from 'react';
import {
  Award,
  BarChart3,
  Car,
  Factory,
  HeartPulse,
  Info,
  ShieldAlert,
  Sun,
  TrendingUp,
  UserCheck,
  Users,
  Wind,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

const PROFILES = [
  { id: 'general', label: 'General Public', desc: 'Healthy adults & commuters', icon: UserCheck },
  { id: 'asthma', label: 'Asthma / Respiratory', desc: 'COPD, bronchitis, sensitive airways', icon: HeartPulse },
  { id: 'child_elderly', label: 'Child or Elderly', desc: 'Children & seniors 65+', icon: Users },
  { id: 'outdoor_worker', label: 'Outdoor Worker', desc: 'Extended outdoor shifts & sports', icon: Wind },
];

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

const MONTH_NAMES = ['', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

export default function HealthAndTrendsTab({
  city,
  profile,
  onProfileChange,
  advisoryData,
  trendsData,
  days,
  onDaysChange,
  evaluationData,
}) {
  const color = advisoryData?.color || '#38bdf8';

  const series = (trendsData?.series || []).map((r) => ({
    date: r.Date,
    aqi: r.AQI,
    pm25: r['PM2.5'],
  }));

  const monthly = (trendsData?.monthly_profile || []).map((m) => ({
    month: MONTH_NAMES[m.month] || m.month,
    aqi: m.AQI,
  }));

  const xgb24 = evaluationData?.evaluation?.summary_tables?.['24h']?.find((m) => m.model === 'XGBoost')?.test_2020;
  const xgb48 = evaluationData?.evaluation?.summary_tables?.['48h']?.find((m) => m.model === 'XGBoost')?.test_2020;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* Public Health Disclaimer */}
      <div className="disclaimer-banner">
        <Info size={18} style={{ flexShrink: 0, marginTop: 1 }} />
        <div>
          <strong>Public Health Notice:</strong>{' '}
          {advisoryData?.disclaimer || 'General informational guidance aligned with CPCB India air quality categories — not medical advice.'}
        </div>
      </div>

      {/* Personalized Health Advisory */}
      <div className="glass-card" style={{ borderColor: `${color}55` }}>
        <div className="card-header">
          <div>
            <div className="card-title">
              <ShieldAlert size={18} color={color} />
              <span>Personalized Health Advisory — {city}</span>
            </div>
            <div className="card-subtitle">Tailored guidance based on current air quality, vulnerability profile & pollution sources</div>
          </div>
          <span className="badge" style={{ background: `${color}22`, color, borderColor: `${color}66` }}>
            AQI {advisoryData?.aqi ?? '—'} • {advisoryData?.category ?? '—'}
          </span>
        </div>

        <div className="grid-4" style={{ marginBottom: 16 }}>
          {PROFILES.map((p) => {
            const Icon = p.icon;
            const active = profile === p.id;
            return (
              <button
                key={p.id}
                type="button"
                className={`profile-card ${active ? 'active' : ''}`}
                onClick={() => onProfileChange(p.id)}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontWeight: 600, fontSize: '0.88rem' }}>
                  <Icon size={16} color={active ? '#38bdf8' : '#94a3b8'} />
                  {p.label}
                </div>
                <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>{p.desc}</span>
              </button>
            );
          })}
        </div>

        {advisoryData && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div style={{ padding: '13px 16px', borderRadius: 12, background: `${color}14`, border: `1px solid ${color}44` }}>
              <div style={{ fontSize: '0.74rem', textTransform: 'uppercase', letterSpacing: '0.06em', color }}>
                Risk Level: {advisoryData.risk_level}
              </div>
              <div style={{ fontSize: '1.05rem', fontWeight: 700, marginTop: 4 }}>{advisoryData.headline}</div>
              <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: 4 }}>
                {advisoryData.cpcb_impact}
              </div>
            </div>

            <div className="grid-3">
              <div className="stat-tile">
                <div className="stat-label">Outdoor Activity</div>
                <div style={{ fontSize: '0.87rem', lineHeight: 1.5 }}>{advisoryData.outdoor_activity}</div>
              </div>
              <div className="stat-tile">
                <div className="stat-label">Mask & Respirator Guidance</div>
                <div style={{ fontSize: '0.87rem', lineHeight: 1.5 }}>{advisoryData.mask_guidance}</div>
              </div>
              <div className="stat-tile">
                <div className="stat-label">Indoor Air Protection</div>
                <div style={{ fontSize: '0.87rem', lineHeight: 1.5 }}>{advisoryData.indoor_air_guidance}</div>
              </div>
            </div>

            <div className="grid-2">
              <div className="stat-tile">
                <div className="stat-label">Key Precautions</div>
                <ul style={{ paddingLeft: 18, marginTop: 6, display: 'flex', flexDirection: 'column', gap: 5, fontSize: '0.85rem' }}>
                  {(advisoryData.health_precautions || []).map((item, i) => (
                    <li key={i}>{item}</li>
                  ))}
                </ul>
              </div>
              <div className="stat-tile">
                <div className="stat-label">Primary Pollutant Impact ({advisoryData.dominant_pollutant})</div>
                <div style={{ fontSize: '0.85rem', lineHeight: 1.55, marginTop: 6 }}>{advisoryData.pollutant_guidance}</div>
              </div>
            </div>

            {advisoryData.hazardous_sources?.sources?.length > 0 && (
              <div>
                <div className="stat-label" style={{ marginBottom: 8 }}>
                  Hazardous Components: Factories, Vehicular Exhaust & Air Impurities
                </div>
                <div className="grid-2" style={{ gap: 12 }}>
                  {advisoryData.hazardous_sources.sources.map((src) => {
                    const Icon = SOURCE_ICONS[src.id] || ShieldAlert;
                    const tColor = TIER_COLORS[src.risk_tier] || '#38bdf8';
                    return (
                      <div key={src.id} className="stat-tile" style={{ borderColor: `${tColor}44` }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 5 }}>
                          <span style={{ display: 'flex', alignItems: 'center', gap: 7, fontWeight: 700, fontSize: '0.88rem' }}>
                            <Icon size={15} color={tColor} />
                            {src.title}
                          </span>
                          <span className="badge" style={{ background: `${tColor}20`, color: tColor }}>{src.risk_tier}</span>
                        </div>
                        <div className="font-mono" style={{ fontSize: '0.77rem', color: '#e2e8f0', marginBottom: 4 }}>{src.pollutants}</div>
                        <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', lineHeight: 1.42, marginBottom: 4 }}>{src.mechanism}</div>
                        <div style={{ fontSize: '0.8rem', color: '#bae6fd', lineHeight: 1.42 }}>
                          <strong>Action:</strong> {src.action}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Location Trends & Seasonality */}
      {trendsData && series.length > 0 && (
        <div className="grid-2">
          <div className="glass-card">
            <div className="card-header">
              <div>
                <div className="card-title">
                  <TrendingUp size={17} color="#38bdf8" />
                  <span>AQI Trend — {city}</span>
                </div>
                <div className="card-subtitle">
                  {trendsData.has_historical_db ? `${trendsData.days_returned} days (Historical DB)` : `Last ${trendsData.days_returned} days (Live)`}
                </div>
              </div>
              {trendsData.has_historical_db && (
                <div className="hud-pill-group">
                  {[90, 365, 2050].map((d) => (
                    <button key={d} type="button" className={`hud-btn ${days === d ? 'active' : ''}`} onClick={() => onDaysChange(d)}>
                      {d === 2050 ? 'All' : `${d}d`}
                    </button>
                  ))}
                </div>
              )}
            </div>
            <div style={{ height: 260 }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={series} margin={{ top: 6, right: 12, left: -14, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis dataKey="date" stroke="#94a3b8" fontSize={11} minTickGap={35} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid rgba(56,189,248,0.35)', borderRadius: 10, fontSize: 12 }} />
                  <Line type="monotone" dataKey="aqi" name="AQI" stroke="#38bdf8" strokeWidth={1.9} dot={false} />
                  <Line type="monotone" dataKey="pm25" name="PM2.5" stroke="#f97316" strokeWidth={1.4} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="glass-card">
            <div className="card-header">
              <div className="card-title">
                <BarChart3 size={17} color="#f59e0b" />
                <span>Monthly Seasonality ({city})</span>
              </div>
              <span className="card-subtitle">Average AQI by month</span>
            </div>
            <div style={{ height: 260 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={monthly} margin={{ top: 6, right: 10, left: -14, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis dataKey="month" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', border: '1px solid rgba(56,189,248,0.35)', borderRadius: 10, fontSize: 12 }} />
                  <Bar dataKey="aqi" name="Mean AQI" fill="#f59e0b" radius={[5, 5, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Compact Forecast Model Accuracy Summary */}
      {xgb24 && (
        <div className="glass-card" style={{ padding: '14px 18px' }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.9rem', fontWeight: 600 }}>
              <Award size={16} color="#38bdf8" />
              <span>XGBoost Forecast Engine Accuracy (Held-Out 2020 Test)</span>
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, fontSize: '0.82rem' }}>
              <span className="badge badge-cyan">24h MAE: <strong className="font-mono">{xgb24.mae}</strong> • R²: <strong className="font-mono">{xgb24.r2}</strong></span>
              {xgb48 && <span className="badge badge-cyan">48h MAE: <strong className="font-mono">{xgb48.mae}</strong> • R²: <strong className="font-mono">{xgb48.r2}</strong></span>}
              <span className="badge badge-live">CPCB Bucket Accuracy: <strong className="font-mono">{xgb24.bucket_acc_pct}%</strong></span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
