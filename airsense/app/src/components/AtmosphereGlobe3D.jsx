import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { Globe, MapPin, Pause, Play, RotateCcw, Sparkles } from 'lucide-react';

const GLOBE_RADIUS = 1.6;

// Simplified India + Peninsular coastline contour for crisp visual anchoring
const INDIA_OUTLINE = [
  [23.7, 68.5], [22.8, 69.0], [21.6, 69.6], [20.7, 70.9], [21.6, 72.2],
  [20.2, 72.7], [19.0, 72.8], [17.0, 73.3], [15.4, 73.8], [13.5, 74.7],
  [11.2, 75.8], [9.5, 76.3], [8.1, 77.5], [9.2, 79.3], [10.8, 79.8],
  [13.1, 80.3], [15.8, 80.8], [17.7, 83.3], [19.8, 85.8], [21.5, 87.1],
  [22.2, 88.9], [21.7, 92.0], [23.8, 92.6], [26.1, 91.7], [27.8, 95.5],
  [27.2, 88.6], [26.8, 84.5], [28.6, 81.0], [30.4, 79.0], [32.7, 76.5],
  [34.2, 74.5], [32.3, 74.6], [30.1, 73.8], [27.9, 70.5], [25.2, 70.5],
  [24.0, 68.8], [23.7, 68.5],
];

function latLonToVec3(lat, lon, radius = GLOBE_RADIUS) {
  const phi = (90 - lat) * (Math.PI / 180);
  const theta = (lon + 180) * (Math.PI / 180);
  return new THREE.Vector3(
    -radius * Math.sin(phi) * Math.cos(theta),
    radius * Math.cos(phi),
    radius * Math.sin(phi) * Math.sin(theta),
  );
}

function pm25ToColor(pm25) {
  if (pm25 <= 30) return new THREE.Color('#10b981');
  if (pm25 <= 60) return new THREE.Color('#84cc16');
  if (pm25 <= 90) return new THREE.Color('#f59e0b');
  if (pm25 <= 120) return new THREE.Color('#f97316');
  if (pm25 <= 200) return new THREE.Color('#ef4444');
  return new THREE.Color('#a855f7');
}

function getTargetSphericalForScope(scope, locObj) {
  if (scope === 'global' && !locObj) {
    return { theta: -1.35, phi: 1.15, dist: 5.1 };
  }
  const lat = locObj?.latitude ?? 22.0;
  const lon = locObj?.longitude ?? 79.5;
  const v = latLonToVec3(lat, lon, 1.0).normalize();
  const dist = scope === 'global' ? 3.85 : 3.05;
  const phi = Math.acos(THREE.MathUtils.clamp(v.y, -0.99, 0.99));
  const theta = Math.atan2(v.x, v.z);
  return { theta, phi, dist };
}

export default function AtmosphereGlobe3D({
  cities,
  selectedCity,
  activeLocation,
  onSelectCity,
  camsGrid,
  camsScope,
  onScopeChange,
  camsStep,
  onStepChange,
  currentData,
}) {
  const mountRef = useRef(null);
  const sceneRefs = useRef({});
  const onSelectCityRef = useRef(onSelectCity);
  onSelectCityRef.current = onSelectCity;

  const [autoRotate, setAutoRotate] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [hoverInfo, setHoverInfo] = useState(null);

  const autoRotateRef = useRef(autoRotate);
  autoRotateRef.current = autoRotate;

  // Auto-advance 48h CAMS time steps when Play is toggled
  useEffect(() => {
    if (!playing) return undefined;
    const id = setInterval(() => {
      onStepChange((prev) => (prev + 1) % 9);
    }, 1100);
    return () => clearInterval(id);
  }, [playing, onStepChange]);

  // Initialize Three.js Scene once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return undefined;

    const width = container.clientWidth || 720;
    const height = container.clientHeight || 560;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.appendChild(renderer.domElement);

    // Lighting
    scene.add(new THREE.AmbientLight(0x94a3b8, 1.1));
    const keyLight = new THREE.DirectionalLight(0x7dd3fc, 1.6);
    keyLight.position.set(5, 4, 4);
    scene.add(keyLight);

    // Starfield backdrop
    const starGeo = new THREE.BufferGeometry();
    const starPos = new Float32Array(900 * 3);
    for (let i = 0; i < 900; i += 1) {
      const r = 18 + Math.random() * 18;
      const a = Math.random() * Math.PI * 2;
      const b = Math.acos(2 * Math.random() - 1);
      starPos[i * 3] = r * Math.sin(b) * Math.cos(a);
      starPos[i * 3 + 1] = r * Math.cos(b);
      starPos[i * 3 + 2] = r * Math.sin(b) * Math.sin(a);
    }
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    const stars = new THREE.Points(
      starGeo,
      new THREE.PointsMaterial({ color: 0x64748b, size: 0.055, transparent: true, opacity: 0.65 }),
    );
    scene.add(stars);

    const globeGroup = new THREE.Group();
    scene.add(globeGroup);

    // Dark obsidian Earth core
    const earthGeo = new THREE.SphereGeometry(GLOBE_RADIUS, 64, 64);
    const earthMat = new THREE.MeshPhongMaterial({
      color: 0x071226,
      emissive: 0x030917,
      specular: 0x1e3a5f,
      shininess: 18,
    });
    globeGroup.add(new THREE.Mesh(earthGeo, earthMat));

    // Graticule grid sphere
    const wireGeo = new THREE.SphereGeometry(GLOBE_RADIUS * 1.003, 36, 18);
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x1e3a5f,
      wireframe: true,
      transparent: true,
      opacity: 0.28,
    });
    globeGroup.add(new THREE.Mesh(wireGeo, wireMat));

    // Atmospheric Fresnel glow rim
    const atmoGeo = new THREE.SphereGeometry(GLOBE_RADIUS * 1.06, 64, 64);
    const atmoMat = new THREE.ShaderMaterial({
      transparent: true,
      side: THREE.BackSide,
      blending: THREE.AdditiveBlending,
      vertexShader: `
        varying vec3 vNormal;
        void main() {
          vNormal = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec3 vNormal;
        void main() {
          float intensity = pow(0.66 - dot(vNormal, vec3(0.0, 0.0, 1.0)), 3.2);
          gl_FragColor = vec4(0.22, 0.74, 0.97, 1.0) * intensity * 0.85;
        }
      `,
    });
    globeGroup.add(new THREE.Mesh(atmoGeo, atmoMat));

    // India coastal border polyline
    const indiaPts = INDIA_OUTLINE.map(([la, lo]) => latLonToVec3(la, lo, GLOBE_RADIUS * 1.007));
    const indiaLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(indiaPts),
      new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.78 }),
    );
    globeGroup.add(indiaLine);

    // Dynamic groups for CAMS spatial field, city beacons, and ambient aerosol particles
    const camsGroup = new THREE.Group();
    const citiesGroup = new THREE.Group();
    globeGroup.add(camsGroup);
    globeGroup.add(citiesGroup);

    // Ambient aerosol particles drifting gently with live wind speed
    const aeroCount = 220;
    const aeroPos = new Float32Array(aeroCount * 3);
    for (let i = 0; i < aeroCount; i += 1) {
      const r = GLOBE_RADIUS * (1.03 + Math.random() * 0.22);
      const lat = 6 + Math.random() * 32;
      const lon = 68 + Math.random() * 28;
      const v = latLonToVec3(lat, lon, r);
      aeroPos[i * 3] = v.x;
      aeroPos[i * 3 + 1] = v.y;
      aeroPos[i * 3 + 2] = v.z;
    }
    const aeroGeo = new THREE.BufferGeometry();
    aeroGeo.setAttribute('position', new THREE.BufferAttribute(aeroPos, 3));
    const aeroMat = new THREE.PointsMaterial({
      color: 0x7dd3fc,
      size: 0.024,
      transparent: true,
      opacity: 0.5,
      blending: THREE.AdditiveBlending,
    });
    const aeroCloud = new THREE.Points(aeroGeo, aeroMat);
    globeGroup.add(aeroCloud);

    // Spherical orbit camera state focused on India initially
    const initTarget = getTargetSphericalForScope('india', { latitude: 22.0, longitude: 79.5 });
    const camState = {
      theta: initTarget.theta,
      phi: initTarget.phi,
      dist: initTarget.dist,
      targetTheta: initTarget.theta,
      targetPhi: initTarget.phi,
      targetDist: initTarget.dist,
    };

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let isDragging = false;
    let dragMoved = 0;
    let lastX = 0;
    let lastY = 0;

    const domEl = renderer.domElement;
    const onPointerDown = (e) => {
      isDragging = true;
      dragMoved = 0;
      lastX = e.clientX;
      lastY = e.clientY;
    };

    const onPointerMove = (e) => {
      const rect = domEl.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      if (isDragging) {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        dragMoved += Math.abs(dx) + Math.abs(dy);
        lastX = e.clientX;
        lastY = e.clientY;
        camState.targetTheta -= dx * 0.0055;
        camState.targetPhi = THREE.MathUtils.clamp(camState.targetPhi - dy * 0.0055, 0.2, Math.PI - 0.2);
        return;
      }

      // Hover raycast against city beacon hit targets
      const hitMeshes = sceneRefs.current.hitMeshes || [];
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(hitMeshes, false);
      if (hits.length > 0) {
        const cityMeta = hits[0].object.userData.city;
        domEl.style.cursor = 'pointer';
        setHoverInfo({
          x: e.clientX - rect.left,
          y: e.clientY - rect.top,
          city: cityMeta,
        });
      } else {
        domEl.style.cursor = 'grab';
        setHoverInfo(null);
      }
    };

    const onPointerUp = (e) => {
      if (isDragging && dragMoved < 6) {
        const rect = domEl.getBoundingClientRect();
        pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointer, camera);
        const hits = raycaster.intersectObjects(sceneRefs.current.hitMeshes || [], false);
        if (hits.length > 0) {
          onSelectCityRef.current(hits[0].object.userData.city.city);
        }
      }
      isDragging = false;
    };

    const onWheel = (e) => {
      e.preventDefault();
      camState.targetDist = THREE.MathUtils.clamp(camState.targetDist + e.deltaY * 0.0022, 2.25, 6.8);
    };

    domEl.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    domEl.addEventListener('wheel', onWheel, { passive: false });

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || 720;
      const h = container.clientHeight || 560;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', onResize);

    sceneRefs.current = {
      scene,
      camera,
      renderer,
      camsGroup,
      citiesGroup,
      aeroCloud,
      aeroMat,
      camState,
      hitMeshes: [],
      pulseRing: null,
    };

    let animId = 0;
    const clock = new THREE.Clock();
    const animate = () => {
      animId = requestAnimationFrame(animate);
      const elapsed = clock.getElapsedTime();

      if (autoRotateRef.current && !isDragging) {
        camState.targetTheta += 0.0024;
      }

      camState.theta += (camState.targetTheta - camState.theta) * 0.08;
      camState.phi += (camState.targetPhi - camState.phi) * 0.08;
      camState.dist += (camState.targetDist - camState.dist) * 0.08;

      camera.position.set(
        camState.dist * Math.sin(camState.phi) * Math.sin(camState.theta),
        camState.dist * Math.cos(camState.phi),
        camState.dist * Math.sin(camState.phi) * Math.cos(camState.theta),
      );
      camera.lookAt(0, 0, 0);

      // Pulse selected city beacon halo
      if (sceneRefs.current.pulseRing) {
        const s = 1 + 0.35 * Math.sin(elapsed * 3.4);
        sceneRefs.current.pulseRing.scale.set(s, s, 1);
      }

      // Gently drift aerosol cloud proportional to wind speed
      const windFactor = sceneRefs.current.windFactor || 0.0008;
      aeroCloud.rotation.y += windFactor;

      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(animId);
      domEl.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      domEl.removeEventListener('wheel', onWheel);
      window.removeEventListener('resize', onResize);
      renderer.dispose();
      if (container.contains(domEl)) container.removeChild(domEl);
    };
  }, []);

  // Update CAMS spatial PM2.5 particle field whenever camsGrid updates
  useEffect(() => {
    const { camsGroup } = sceneRefs.current;
    if (!camsGroup || !camsGrid?.points) return;

    while (camsGroup.children.length > 0) {
      const child = camsGroup.children[0];
      camsGroup.remove(child);
      if (child.geometry) child.geometry.dispose();
      if (child.material) child.material.dispose();
    }

    const pts = camsGrid.points;
    const positions = new Float32Array(pts.length * 3);
    const colors = new Float32Array(pts.length * 3);

    pts.forEach((p, idx) => {
      const elevate = 1.008 + Math.min(p.pm25 / 320, 1.0) * 0.045;
      const v = latLonToVec3(p.lat, p.lon, GLOBE_RADIUS * elevate);
      positions[idx * 3] = v.x;
      positions[idx * 3 + 1] = v.y;
      positions[idx * 3 + 2] = v.z;

      const c = pm25ToColor(p.pm25);
      colors[idx * 3] = c.r;
      colors[idx * 3 + 1] = c.g;
      colors[idx * 3 + 2] = c.b;
    });

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    const mat = new THREE.PointsMaterial({
      size: camsScope === 'india' ? 0.036 : 0.03,
      vertexColors: true,
      transparent: true,
      opacity: camsScope === 'india' ? 0.72 : 0.58,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    camsGroup.add(new THREE.Points(geo, mat));
  }, [camsGrid, camsScope]);

  // Update 26 City 3D Beacons whenever cities or selectedCity changes
  useEffect(() => {
    const { citiesGroup } = sceneRefs.current;
    if (!citiesGroup || !cities?.length) return;

    while (citiesGroup.children.length > 0) {
      const child = citiesGroup.children[0];
      citiesGroup.remove(child);
      if (child.geometry) child.geometry.dispose();
      if (child.material) child.material.dispose();
    }

    const hitMeshes = [];
    let selectedRing = null;

    // Render all 26 benchmark city beacons plus any custom entered location pin
    const customPresent = activeLocation && !cities.some((x) => x.city.toLowerCase() === activeLocation.name.toLowerCase());
    const combinedMarkers = customPresent
      ? [
          ...cities,
          {
            city: activeLocation.name,
            state: activeLocation.state || activeLocation.country || 'Custom Location',
            region: activeLocation.country || 'Custom',
            latitude: activeLocation.latitude,
            longitude: activeLocation.longitude,
            cams_aqi: currentData?.aqi ?? 100,
            cams_pm25: currentData?.pollutants?.['PM2.5'] ?? 40,
            cams_category: currentData?.category ?? 'Live',
            cams_color: currentData?.color ?? '#38bdf8',
          },
        ]
      : cities;

    combinedMarkers.forEach((c) => {
      const isSelected = c.city.toLowerCase() === (activeLocation?.name || selectedCity).toLowerCase();
      const aqiVal = Number((isSelected && currentData?.aqi) ? currentData.aqi : (c.cams_aqi ?? c.latest_aqi ?? 100));
      const colorHex = (isSelected && currentData?.color) ? currentData.color : (c.cams_color || c.latest_color || '#38bdf8');
      const pillarH = 0.05 + Math.min(aqiVal, 450) / 450 * 0.28;

      const basePos = latLonToVec3(c.latitude, c.longitude, GLOBE_RADIUS * 1.006);
      const normal = basePos.clone().normalize();
      const tipPos = basePos.clone().addScaledVector(normal, pillarH);

      // Pillar cylinder
      const cylGeo = new THREE.CylinderGeometry(isSelected ? 0.015 : 0.009, isSelected ? 0.018 : 0.011, pillarH, 10);
      const cylMat = new THREE.MeshBasicMaterial({ color: isSelected ? '#ffffff' : colorHex });
      const cyl = new THREE.Mesh(cylGeo, cylMat);
      cyl.position.copy(basePos).addScaledVector(normal, pillarH * 0.5);
      cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), normal);
      citiesGroup.add(cyl);

      // Glowing beacon tip
      const tipGeo = new THREE.SphereGeometry(isSelected ? 0.032 : 0.021, 14, 14);
      const tipMat = new THREE.MeshBasicMaterial({ color: colorHex });
      const tip = new THREE.Mesh(tipGeo, tipMat);
      tip.position.copy(tipPos);
      tip.userData = { city: c };
      citiesGroup.add(tip);
      hitMeshes.push(tip);

      // Larger invisible raycast sphere for effortless clicking
      const hitGeo = new THREE.SphereGeometry(0.055, 8, 8);
      const hitMat = new THREE.MeshBasicMaterial({ visible: false });
      const hit = new THREE.Mesh(hitGeo, hitMat);
      hit.position.copy(tipPos);
      hit.userData = { city: c };
      citiesGroup.add(hit);
      hitMeshes.push(hit);

      if (isSelected) {
        const ringGeo = new THREE.RingGeometry(0.035, 0.058, 32);
        const ringMat = new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.9,
        });
        const ring = new THREE.Mesh(ringGeo, ringMat);
        ring.position.copy(basePos).addScaledVector(normal, 0.004);
        ring.lookAt(basePos.clone().addScaledVector(normal, 2.0));
        citiesGroup.add(ring);
        selectedRing = ring;
      }
    });

    sceneRefs.current.hitMeshes = hitMeshes;
    sceneRefs.current.pulseRing = selectedRing;
  }, [cities, selectedCity, activeLocation, currentData]);

  // Smoothly focus camera on scope change or entered/selected location
  const resetView = (targetScope = camsScope) => {
    const camState = sceneRefs.current.camState;
    if (!camState) return;
    const cityObj = activeLocation?.latitude !== undefined
      ? activeLocation
      : (cities.find((c) => c.city === selectedCity) || { latitude: 22.0, longitude: 79.5 });
    const tgt = getTargetSphericalForScope(targetScope, cityObj);
    camState.targetTheta = tgt.theta;
    camState.targetPhi = tgt.phi;
    camState.targetDist = tgt.dist;
  };

  useEffect(() => {
    resetView(camsScope);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [camsScope, selectedCity, activeLocation]);

  // Modulate ambient aerosol particles by selected city live PM2.5 & wind
  useEffect(() => {
    if (!sceneRefs.current.aeroMat || !currentData) return;
    const pm25 = Number(currentData.pollutants?.['PM2.5'] ?? 45);
    const wind = Number(currentData.weather?.wind_speed ?? 8);
    sceneRefs.current.aeroMat.color.copy(pm25ToColor(pm25));
    sceneRefs.current.aeroMat.opacity = Math.min(0.88, 0.28 + pm25 / 220);
    sceneRefs.current.windFactor = 0.0004 + Math.min(wind, 30) * 0.00009;
  }, [currentData]);

  const stepLabel = camsGrid?.available_steps?.[camsStep]
    ? `+${camsGrid.available_steps[camsStep].forecast_hour}h (${camsGrid.available_steps[camsStep].timestamp_utc.slice(5, 16).replace('T', ' ')}Z)`
    : `+${camsStep * 6}h`;

  return (
    <div className="globe-wrapper">
      <div ref={mountRef} style={{ width: '100%', height: '100%', minHeight: 560 }} />

      {/* Top HUD */}
      <div className="globe-hud-top">
        <div className="glass-card" style={{ padding: '10px 14px', borderRadius: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Sparkles size={15} color="#38bdf8" />
            <span style={{ fontSize: '0.84rem', fontWeight: 700 }}>
              3D Atmospheric Particulate Observatory
            </span>
          </div>
          <div style={{ fontSize: '0.73rem', color: 'var(--text-secondary)', marginTop: 2 }}>
            ECMWF/CAMS {camsScope === 'india' ? 'India 0.4°' : 'Global 1.2°'} NetCDF + 26 City Beacons
          </div>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <div className="hud-pill-group">
            <button
              type="button"
              className={`hud-btn ${camsScope === 'india' ? 'active' : ''}`}
              onClick={() => onScopeChange('india')}
            >
              <MapPin size={13} /> India 0.4°
            </button>
            <button
              type="button"
              className={`hud-btn ${camsScope === 'global' ? 'active' : ''}`}
              onClick={() => onScopeChange('global')}
            >
              <Globe size={13} /> Global 1.2°
            </button>
          </div>

          <div className="hud-pill-group">
            <button type="button" className="hud-btn" onClick={() => resetView(camsScope)}>
              <RotateCcw size={13} /> Center
            </button>
          </div>
        </div>
      </div>

      {/* Hover Tooltip */}
      {hoverInfo && (
        <div
          className="globe-tooltip"
          style={{
            left: Math.min(hoverInfo.x + 16, 480),
            top: Math.max(hoverInfo.y - 20, 68),
          }}
        >
          <div style={{ fontWeight: 700, fontSize: '0.88rem' }}>{hoverInfo.city.city}</div>
          <div style={{ fontSize: '0.72rem', color: 'var(--text-secondary)', marginBottom: 6 }}>
            {hoverInfo.city.state} • {hoverInfo.city.region}
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem' }}>
            <span>CAMS PM2.5</span>
            <strong className="font-mono">{hoverInfo.city.cams_pm25} µg/m³</strong>
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem' }}>
            <span>CAMS AQI</span>
            <strong style={{ color: hoverInfo.city.cams_color }}>{hoverInfo.city.cams_aqi} ({hoverInfo.city.cams_category})</strong>
          </div>
          <div style={{ fontSize: '0.7rem', color: 'var(--accent-cyan)', marginTop: 4 }}>
            Click beacon to inspect
          </div>
        </div>
      )}

      {/* Bottom CAMS 48h Time-Step HUD */}
      <div className="globe-hud-bottom">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flex: '1 1 280px' }}>
          <button
            type="button"
            className="hud-btn active"
            style={{ padding: '7px 12px' }}
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? <Pause size={14} /> : <Play size={14} />}
            {playing ? 'Pause' : 'Play 48h'}
          </button>
          <input
            type="range"
            min={0}
            max={8}
            step={1}
            value={camsStep}
            onChange={(e) => onStepChange(Number(e.target.value))}
            style={{ flex: 1, accentColor: '#38bdf8', cursor: 'pointer' }}
          />
          <span className="font-mono" style={{ fontSize: '0.75rem', color: '#bae6fd', minWidth: 145 }}>
            {stepLabel}
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 12, fontSize: '0.74rem', color: 'var(--text-secondary)' }}>
          <span>Grid Peak PM2.5: <strong className="font-mono" style={{ color: '#f8fafc' }}>{camsGrid?.stats?.pm25_max ?? '—'}</strong> µg/m³</span>
          <span>Click any beacon • Drag to orbit</span>
        </div>
      </div>
    </div>
  );
}
