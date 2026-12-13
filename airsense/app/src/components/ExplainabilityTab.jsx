import React from 'react';
import { Brain, Sparkles } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export default function ExplainabilityTab({
  city,
  explainData,
  horizon,
  onHorizonChange,
}) {
  if (!explainData) {
    return (
      <div className="glass-card">
        <span style={{ color: 'var(--text-secondary)' }}>Computing SHAP TreeExplainer values...</span>
      </div>
    );
  }

  const localDrivers = (explainData.top_drivers || []).map((d) => ({
    name: `${d.label} (${d.value_display})`,
    shap: d.shap_value,
    direction: d.direction,
  }));

  const globalImportance = (explainData.global_importance || []).map((g) => ({
    name: g.label,
    meanAbs: g.mean_abs_shap,
  }));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* Plain-Language Narrative Hero */}
      <div className="glass-card" style={{ borderColor: 'rgba(168, 85, 247, 0.35)' }}>
        <div className="card-header">
          <div>
            <div className="card-title">
              <Brain size={18} color="#c084fc" />
              <span>SHAP Explainability Engine — {city}</span>
            </div>
            <div className="card-subtitle">
              Exact TreeExplainer attribution on trained XGBoost model ({explainData.source})
            </div>
          </div>

          <div className="hud-pill-group">
            <button
              type="button"
              className={`hud-btn ${horizon === '24h' ? 'active' : ''}`}
              onClick={() => onHorizonChange('24h')}
            >
              24h (t+1)
            </button>
            <button
              type="button"
              className={`hud-btn ${horizon === '48h' ? 'active' : ''}`}
              onClick={() => onHorizonChange('48h')}
            >
              48h (t+2)
            </button>
          </div>
        </div>

        <div
          style={{
            padding: '16px 18px',
            borderRadius: 12,
            background: 'linear-gradient(135deg, rgba(168,85,247,0.14), rgba(56,189,248,0.1))',
            border: '1px solid rgba(168, 85, 247, 0.32)',
            display: 'flex',
            alignItems: 'flex-start',
            gap: 12,
            marginBottom: 16,
          }}
        >
          <Sparkles size={20} color="#d8b4fe" style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <div style={{ fontSize: '0.75rem', textTransform: 'uppercase', letterSpacing: '0.06em', color: '#d8b4fe', marginBottom: 4 }}>
              Plain-Language Forecast Reason
            </div>
            <div style={{ fontSize: '1.02rem', fontWeight: 600, lineHeight: 1.5, color: '#f8fafc' }}>
              {explainData.narrative}
            </div>
          </div>
        </div>

        <div className="grid-3">
          <div className="stat-tile">
            <div className="stat-label">Model Base Value (E[f(x)])</div>
            <div className="stat-value font-mono">{explainData.base_value}</div>
          </div>
          <div className="stat-tile">
            <div className="stat-label">Net SHAP Shift (Σ φᵢ)</div>
            <div className="stat-value font-mono" style={{ color: explainData.predicted_aqi >= explainData.base_value ? '#f97316' : '#10b981' }}>
              {(explainData.predicted_aqi - explainData.base_value) >= 0 ? '+' : ''}
              {(explainData.predicted_aqi - explainData.base_value).toFixed(1)}
            </div>
          </div>
          <div className="stat-tile">
            <div className="stat-label">Predicted AQI ({horizon})</div>
            <div className="stat-value font-mono" style={{ color: '#38bdf8' }}>{explainData.predicted_aqi}</div>
          </div>
        </div>
      </div>

      {/* Causal AQI Rise/Fall Breakdown */}
      {explainData.aqi_change_analysis && (
        <div className="glass-card">
          <div className="card-header">
            <div className="card-title">Causal Diagnosis: Why AQI Increased / Decreased & Why It Can Happen</div>
            <span className="card-subtitle">Observed shift vs 7-day baseline & forecasted 48h atmospheric drivers</span>
          </div>
          <div className="grid-2" style={{ gap: 16 }}>
            <div className="stat-tile">
              <div className="stat-label">Today vs Yesterday ({explainData.aqi_change_analysis.observed_change?.yesterday_aqi})</div>
              <div style={{ fontWeight: 700, color: '#f8fafc', marginBottom: 8 }}>{explainData.aqi_change_analysis.observed_change?.headline}</div>
              {(explainData.aqi_change_analysis.observed_change?.reasons || []).map((r, i) => (
                <div key={i} style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginBottom: 6, lineHeight: 1.45 }}>
                  <strong style={{ color: '#e2e8f0' }}>{r.factor}</strong> ({r.impact}): {r.why}
                </div>
              ))}
            </div>
            <div className="stat-tile">
              <div className="stat-label">Why Future Change Can Occur (24h–48h)</div>
              <div style={{ fontWeight: 700, color: '#7dd3fc', marginBottom: 8 }}>{explainData.aqi_change_analysis.forecast_change?.headline}</div>
              {(explainData.aqi_change_analysis.forecast_change?.reasons || []).map((r, i) => (
                <div key={i} style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginBottom: 6, lineHeight: 1.45 }}>
                  <strong style={{ color: '#e2e8f0' }}>{r.factor}</strong> ({r.impact}): {r.why}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Local Force Chart + Global Importance */}
      <div className="grid-2">
        <div className="glass-card">
          <div className="card-header">
            <div className="card-title">Local SHAP Drivers (Current Forecast)</div>
            <span className="card-subtitle">Red pushes AQI up • Teal pulls AQI down</span>
          </div>
          <div style={{ height: 370 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={localDrivers} layout="vertical" margin={{ top: 6, right: 20, left: 20, bottom: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                <YAxis type="category" dataKey="name" width={190} stroke="#cbd5e1" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', border: '1px solid rgba(56,189,248,0.3)', borderRadius: 10, fontSize: 12 }}
                  formatter={(v) => [`${v > 0 ? '+' : ''}${v} AQI`, 'SHAP Contribution']}
                />
                <ReferenceLine x={0} stroke="#64748b" />
                <Bar dataKey="shap" radius={[4, 4, 4, 4]}>
                  {localDrivers.map((entry, idx) => (
                    <Cell key={idx} fill={entry.shap >= 0 ? '#f97316' : '#2dd4bf'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="glass-card">
          <div className="card-header">
            <div className="card-title">Global Feature Importance (Mean |SHAP|)</div>
            <span className="card-subtitle">Across 1,000 validation/test samples</span>
          </div>
          <div style={{ height: 370 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={globalImportance} layout="vertical" margin={{ top: 6, right: 20, left: 20, bottom: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis type="number" stroke="#94a3b8" fontSize={11} />
                <YAxis type="category" dataKey="name" width={175} stroke="#cbd5e1" fontSize={11} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', border: '1px solid rgba(56,189,248,0.3)', borderRadius: 10, fontSize: 12 }}
                  formatter={(v) => [`${v} AQI`, 'Mean |SHAP|']}
                />
                <Bar dataKey="meanAbs" fill="#38bdf8" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
