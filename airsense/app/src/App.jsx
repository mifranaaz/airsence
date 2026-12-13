import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Brain,
  Clock,
  Globe2,
  MapPin,
  Search,
  ShieldCheck,
  Wind,
} from 'lucide-react';
import { api } from './api';
import AtmosphereGlobe3D from './components/AtmosphereGlobe3D';
import ExplainabilityTab from './components/ExplainabilityTab';
import HealthAndTrendsTab from './components/HealthAndTrendsTab';
import OverviewDeck from './components/OverviewDeck';

const TABS = [
  { id: 'overview', label: '3D Live Air & Forecast', icon: Globe2 },
  { id: 'explain', label: 'Why AQI Changed (AI)', icon: Brain },
  { id: 'advisory', label: 'Health Advisory & Trends', icon: ShieldCheck },
];

const QUICK_CITIES = ['Delhi', 'Mumbai', 'Bengaluru', 'Pune', 'Kolkata', 'Chennai'];

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [cities, setCities] = useState([]);
  const [activeLocation, setActiveLocation] = useState({
    name: 'Delhi',
    state: 'Delhi',
    country: 'India',
    latitude: 28.6139,
    longitude: 77.209,
    is_dataset_city: true,
  });

  const [searchQuery, setSearchQuery] = useState('');
  const [searchResults, setSearchResults] = useState([]);
  const [showDropdown, setShowDropdown] = useState(false);
  const searchWrapRef = useRef(null);

  const [nowClock, setNowClock] = useState(() => new Date());

  const [camsScope, setCamsScope] = useState('india');
  const [camsStep, setCamsStep] = useState(0);
  const [camsGrid, setCamsGrid] = useState(null);

  const [currentData, setCurrentData] = useState(null);
  const [forecastData, setForecastData] = useState(null);
  const [explainData, setExplainData] = useState(null);
  const [explainHorizon, setExplainHorizon] = useState('24h');

  const [profile, setProfile] = useState('general');
  const [advisoryData, setAdvisoryData] = useState(null);

  const [trendsDays, setTrendsDays] = useState(365);
  const [trendsData, setTrendsData] = useState(null);
  const [evaluationData, setEvaluationData] = useState(null);

  const [loadingCity, setLoadingCity] = useState(false);
  const [apiError, setApiError] = useState('');

  // Live current date & time tick (1s)
  useEffect(() => {
    const id = setInterval(() => setNowClock(new Date()), 1000);
    return () => clearInterval(id);
  }, []);

  const clockStr = nowClock.toLocaleString('en-IN', {
    weekday: 'short',
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: true,
  });

  useEffect(() => {
    const onDocClick = (e) => {
      if (searchWrapRef.current && !searchWrapRef.current.contains(e.target)) {
        setShowDropdown(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, []);

  // Debounced live location search
  useEffect(() => {
    const q = searchQuery.trim();
    if (q.length < 2) {
      setSearchResults([]);
      return undefined;
    }
    const timer = setTimeout(() => {
      api.searchLocation(q)
        .then((res) => {
          setSearchResults(res.results || []);
          setShowDropdown(true);
        })
        .catch(() => {});
    }, 280);
    return () => clearTimeout(timer);
  }, [searchQuery]);

  const chooseLocation = useCallback((locObj) => {
    setActiveLocation(locObj);
    setShowDropdown(false);
    setSearchQuery('');
    const inIndia = locObj.latitude >= 4.4 && locObj.latitude <= 39.9 && locObj.longitude >= 66.4 && locObj.longitude <= 99.6;
    setCamsScope(inIndia ? 'india' : 'global');
  }, []);

  const handleSelectCityName = useCallback((cityName) => {
    const found = cities.find((c) => c.city.toLowerCase() === cityName.toLowerCase());
    if (found) {
      chooseLocation({
        name: found.city,
        state: found.state,
        country: 'India',
        latitude: found.latitude,
        longitude: found.longitude,
        is_dataset_city: true,
      });
    } else {
      api.searchLocation(cityName)
        .then((res) => chooseLocation(res.results?.[0] || { name: cityName }))
        .catch(() => chooseLocation({ name: cityName }));
    }
  }, [cities, chooseLocation]);

  const handleSearchSubmit = async (e) => {
    e.preventDefault();
    const q = searchQuery.trim();
    if (!q) return;
    if (searchResults.length > 0) {
      chooseLocation(searchResults[0]);
      return;
    }
    try {
      const res = await api.searchLocation(q);
      chooseLocation(res.results?.[0] || { name: q });
    } catch {
      chooseLocation({ name: q });
    }
  };

  // Bootstrap 26 globe cities + evaluation summary
  useEffect(() => {
    Promise.all([api.cities(), api.evaluation()])
      .then(([c, ev]) => {
        setCities(c.cities || []);
        setEvaluationData(ev);
      })
      .catch((err) => setApiError(err.message));
  }, []);

  // Load CAMS 3D Grid
  useEffect(() => {
    api.camsGrid(camsScope, camsStep)
      .then(setCamsGrid)
      .catch((err) => console.error('CAMS grid error:', err));
  }, [camsScope, camsStep]);

  // Load live telemetry + XGBoost 48h weather-driven forecast
  useEffect(() => {
    let active = true;
    setLoadingCity(true);
    setApiError('');
    Promise.all([
      api.current(activeLocation, 'auto'),
      api.forecast(activeLocation, 'xgboost', 'auto'),
    ])
      .then(([cur, fc]) => {
        if (!active) return;
        setCurrentData(cur);
        setForecastData(fc);
      })
      .catch((err) => {
        if (active) setApiError(err.message);
      })
      .finally(() => {
        if (active) setLoadingCity(false);
      });
    return () => { active = false; };
  }, [activeLocation]);

  // Load SHAP explanation
  useEffect(() => {
    api.explain(activeLocation, explainHorizon, 'auto')
      .then(setExplainData)
      .catch((err) => console.error('Explain error:', err));
  }, [activeLocation, explainHorizon]);

  // Load personalized health advisory + hazardous sources
  useEffect(() => {
    api.advisory({
      loc: activeLocation,
      profile,
      dominant_pollutant: currentData?.dominant_pollutant,
      source: 'auto',
    })
      .then(setAdvisoryData)
      .catch((err) => console.error('Advisory error:', err));
  }, [activeLocation, profile, currentData?.dominant_pollutant]);

  // Load location AQI trends
  useEffect(() => {
    api.trends(activeLocation, trendsDays)
      .then(setTrendsData)
      .catch((err) => console.error('Trends error:', err));
  }, [activeLocation, trendsDays]);

  return (
    <div className="app-shell">
      {/* Clean Streamlined Top Bar */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-orb">
            <Wind size={20} />
          </div>
          <div>
            <div className="brand-title">AirSense</div>
            <div className="brand-sub">Real-Time AQI, 48h Weather Forecast & Health Advisory</div>
          </div>
        </div>

        <div className="controls-bar">
          {/* Live Current Date & Time */}
          <div className="clock-pill font-mono tabular-nums" title="Current Local Date & Time">
            <Clock size={14} color="#38bdf8" />
            <span>{clockStr}</span>
          </div>

          {/* Enter Any Location Search */}
          <div className="search-wrap" ref={searchWrapRef}>
            <form onSubmit={handleSearchSubmit} className="control-group" style={{ minWidth: 265 }}>
              <Search size={14} color="#38bdf8" />
              <input
                type="text"
                placeholder="Enter any city or location..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onFocus={() => searchResults.length > 0 && setShowDropdown(true)}
                style={{ width: '100%' }}
              />
            </form>
            {showDropdown && searchResults.length > 0 && (
              <div className="search-dropdown">
                {searchResults.map((r, idx) => (
                  <button
                    key={`${r.name}-${idx}`}
                    type="button"
                    className="search-item"
                    onClick={() => chooseLocation(r)}
                  >
                    <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      <MapPin size={13} color="#38bdf8" />
                      <strong>{r.name}</strong>
                      <span style={{ color: 'var(--text-secondary)', fontSize: '0.75rem' }}>
                        {r.state}{r.country && r.state !== r.country ? `, ${r.country}` : ''}
                      </span>
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Quick Location Chips */}
          <div className="hud-pill-group">
            {QUICK_CITIES.map((cityName) => (
              <button
                key={cityName}
                type="button"
                className={`hud-btn ${activeLocation.name.toLowerCase() === cityName.toLowerCase() ? 'active' : ''}`}
                onClick={() => handleSelectCityName(cityName)}
              >
                {cityName}
              </button>
            ))}
          </div>
        </div>
      </header>

      {/* 3 Streamlined Navigation Tabs */}
      <nav className="nav-tabs">
        {TABS.map((t) => {
          const Icon = t.icon;
          return (
            <button
              key={t.id}
              type="button"
              className={`nav-tab ${activeTab === t.id ? 'active' : ''}`}
              onClick={() => setActiveTab(t.id)}
            >
              <Icon size={16} />
              <span>{t.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Main Content */}
      <main className="main-content">
        {apiError && (
          <div className="disclaimer-banner" style={{ borderColor: 'rgba(239,68,68,0.45)', color: '#fecaca', background: 'rgba(239,68,68,0.12)' }}>
            <Activity size={17} />
            <span>Notice: {apiError}</span>
          </div>
        )}

        {activeTab === 'overview' && (
          <div className="overview-hero-grid">
            <AtmosphereGlobe3D
              cities={cities}
              selectedCity={activeLocation.name}
              activeLocation={activeLocation}
              onSelectCity={handleSelectCityName}
              camsGrid={camsGrid}
              camsScope={camsScope}
              onScopeChange={setCamsScope}
              camsStep={camsStep}
              onStepChange={setCamsStep}
              currentData={currentData}
            />
            <OverviewDeck
              currentData={currentData}
              forecastData={forecastData}
              loading={loadingCity}
              clockStr={clockStr}
            />
          </div>
        )}

        {activeTab === 'explain' && (
          <ExplainabilityTab
            city={activeLocation.name}
            explainData={explainData}
            horizon={explainHorizon}
            onHorizonChange={setExplainHorizon}
          />
        )}

        {activeTab === 'advisory' && (
          <HealthAndTrendsTab
            city={activeLocation.name}
            profile={profile}
            onProfileChange={setProfile}
            advisoryData={advisoryData}
            trendsData={trendsData}
            days={trendsDays}
            onDaysChange={setTrendsDays}
            evaluationData={evaluationData}
          />
        )}
      </main>
    </div>
  );
}
