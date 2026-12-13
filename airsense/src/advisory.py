"""Personalized Health Advisory Engine keyed by CPCB AQI category and user profile."""

from typing import Any, Dict, Optional

from .aqi import assign_aqi_category
from .config import CPCB_CATEGORY_META

DISCLAIMER_TEXT = (
    "General informational guidance aligned with CPCB India air quality categories — "
    "not medical advice. Consult a qualified physician if you experience respiratory or "
    "cardiovascular symptoms."
)

PROFILE_LABELS: Dict[str, str] = {
    "general": "General Public",
    "asthma": "Asthma / Respiratory Condition",
    "child_elderly": "Child or Elderly",
    "outdoor_worker": "Outdoor Worker / Athlete",
}

POLLUTANT_NOTES: Dict[str, str] = {
    "PM2.5": "Fine particulate matter (PM2.5) penetrates deep into alveoli and bloodstream; tight-fitting N95/FFP2 filtration is effective.",
    "PM10": "Coarse dust and aerosols (PM10) irritate upper airways and eyes; wet-mopping indoors and sunglasses/masks reduce exposure.",
    "NO2": "Traffic-related nitrogen dioxide (NO2) peaks near busy arterial roads during rush hours; avoid roadside jogging.",
    "O3": "Ground-level ozone (O3) spikes in warm afternoon sunlight; schedule outdoor errands early morning or after sunset.",
    "CO": "Carbon monoxide (CO) reduces oxygen delivery; avoid enclosed parking garages and congested intersections.",
    "SO2": "Sulfur dioxide (SO2) can trigger rapid bronchospasm in asthmatics near industrial corridors.",
    "NH3": "Ammonia (NH3) primarily irritates eyes and throat near agricultural or waste zones.",
}

ADVISORY_MATRIX: Dict[str, Dict[str, Dict[str, Any]]] = {
    "Good": {
        "general": {
            "risk_level": "Low",
            "headline": "Ideal air quality for all outdoor activities.",
            "outdoor_activity": "Enjoy outdoor exercise, cycling, and open-air community activities freely.",
            "mask_guidance": "No mask required.",
            "indoor_air_guidance": "Open windows to naturally ventilate indoor living spaces.",
            "health_precautions": ["Stay hydrated during vigorous outdoor exercise."],
        },
        "asthma": {
            "risk_level": "Low",
            "headline": "Safe ambient conditions; maintain normal routine.",
            "outdoor_activity": "Normal outdoor exercise is safe; monitor personal triggers like cold dry air or pollen.",
            "mask_guidance": "No mask needed for air pollution.",
            "indoor_air_guidance": "Natural cross-ventilation is safe.",
            "health_precautions": ["Keep prescribed rescue inhaler handy as routine precaution."],
        },
        "child_elderly": {
            "risk_level": "Low",
            "headline": "Safe for outdoor play and morning/evening walks.",
            "outdoor_activity": "Encourage outdoor play and gentle walking in parks.",
            "mask_guidance": "No mask required.",
            "indoor_air_guidance": "Ventilate rooms during morning and daytime hours.",
            "health_precautions": ["Standard hydration and sun protection."],
        },
        "outdoor_worker": {
            "risk_level": "Low",
            "headline": "Unrestricted outdoor work conditions.",
            "outdoor_activity": "Full outdoor shift capacity without AQI-driven restrictions.",
            "mask_guidance": "Use standard site dust protection only if generating mechanical dust.",
            "indoor_air_guidance": "Natural ventilation in break areas.",
            "health_precautions": ["Follow routine occupational heat and hydration breaks."],
        },
    },
    "Satisfactory": {
        "general": {
            "risk_level": "Low-Moderate",
            "headline": "Acceptable air quality; minor discomfort only for highly sensitive individuals.",
            "outdoor_activity": "Proceed with regular outdoor workouts and commuting.",
            "mask_guidance": "Optional surgical/N95 mask only along heavy-traffic corridors.",
            "indoor_air_guidance": "Ventilate during low-traffic hours (late morning or mid-afternoon).",
            "health_precautions": ["Check forecast trends before planning multi-hour outdoor events."],
        },
        "asthma": {
            "risk_level": "Moderate",
            "headline": "Generally tolerable, but watch for mild airway irritation.",
            "outdoor_activity": "Keep moderate exercise; warm up gradually and avoid busy roadways.",
            "mask_guidance": "Carry a certified N95 mask for dusty or congested transit zones.",
            "indoor_air_guidance": "Keep windows closed near main roads during peak rush hour.",
            "health_precautions": [
                "Carry reliever inhaler during outdoor activity.",
                "Pause activity if wheezing or throat dryness appears.",
            ],
        },
        "child_elderly": {
            "risk_level": "Low-Moderate",
            "headline": "Safe for routine outdoor time with light traffic awareness.",
            "outdoor_activity": "Outdoor play and walks are fine in green spaces away from traffic.",
            "mask_guidance": "Not required in residential parks; optional in heavy dust.",
            "indoor_air_guidance": "Prefer mid-day ventilation when boundary layer dispersion improves.",
            "health_precautions": ["Monitor elderly individuals with chronic bronchitis for mild cough."],
        },
        "outdoor_worker": {
            "risk_level": "Low-Moderate",
            "headline": "Normal shift operations; monitor localized roadside dust.",
            "outdoor_activity": "Standard work schedule; schedule heaviest exertion away from peak traffic.",
            "mask_guidance": "Wear N95/FFP2 when working near construction dust or diesel exhaust.",
            "indoor_air_guidance": "Ensure clean drinking water and shaded rest spots.",
            "health_precautions": ["Rinse face and eyes after dusty tasks."],
        },
    },
    "Moderate": {
        "general": {
            "risk_level": "Moderate",
            "headline": "Noticeable particulate load; reduce prolonged high-intensity exertion outdoors.",
            "outdoor_activity": "Prefer moderate-pace outdoor activity; shift long cardio workouts indoors.",
            "mask_guidance": "Wear an N95/KN95 mask during prolonged commuting or dusty conditions.",
            "indoor_air_guidance": "Limit window opening during morning/evening rush hours; wet-dust floors.",
            "health_precautions": [
                "Monitor 24-hour forecast to time outdoor errands during cleaner windows.",
                "Stay hydrated to support airway mucociliary clearance.",
            ],
        },
        "asthma": {
            "risk_level": "Elevated",
            "headline": "Breathing discomfort likely; minimize outdoor exposure and wear filtration.",
            "outdoor_activity": "Move workouts indoors; keep outdoor trips short and low-effort.",
            "mask_guidance": "Wear a well-sealed N95/FFP2 respirator outdoors.",
            "indoor_air_guidance": "Close windows facing roads and run a HEPA air purifier if available.",
            "health_precautions": [
                "Adhere strictly to controller medication schedule.",
                "Keep rescue inhaler accessible at all times and avoid smoke/incense indoors.",
            ],
        },
        "child_elderly": {
            "risk_level": "Elevated",
            "headline": "Limit prolonged outdoor play and strenuous walks.",
            "outdoor_activity": "Reduce outdoor time to short low-exertion outings during mid-afternoon.",
            "mask_guidance": "Use child-sized KN95 or properly fitted N95 outdoors near traffic.",
            "indoor_air_guidance": "Keep doors/windows shut during early morning inversion and evening peaks.",
            "health_precautions": [
                "Watch for persistent coughing, shortness of breath, or fatigue.",
                "Avoid outdoor school assemblies or high-exertion sports if haze is visible.",
            ],
        },
        "outdoor_worker": {
            "risk_level": "Elevated",
            "headline": "Elevated respiratory strain during full shifts; use protective filtration.",
            "outdoor_activity": "Rotate strenuous tasks with indoor/shaded breaks every 60–90 minutes.",
            "mask_guidance": "Mandate properly fitted N95/FFP2 mask (avoid cloth masks for fine PM2.5).",
            "indoor_air_guidance": "Provide enclosed break rooms with filtered air or damp dust suppression.",
            "health_precautions": [
                "Hydrate frequently and report chest tightness or dizziness promptly.",
                "Replace disposable N95 masks once breathing resistance rises or damp.",
            ],
        },
    },
    "Poor": {
        "general": {
            "risk_level": "High",
            "headline": "Unhealthy air for most residents; shift exercise indoors and mask up outdoors.",
            "outdoor_activity": "Avoid outdoor running, cycling, and prolonged outdoor gatherings.",
            "mask_guidance": "Wear a well-fitted N95 or N99 mask whenever stepping outdoors.",
            "indoor_air_guidance": "Keep windows sealed; run HEPA purifier (or DIY box-fan MERV-13 filter); avoid frying/incense.",
            "health_precautions": [
                "Use public transit or closed-window recirculation mode in cars.",
                "Rinse nasal passages and eyes after outdoor exposure.",
            ],
        },
        "asthma": {
            "risk_level": "Very High",
            "headline": "High risk of asthma flare-ups; stay indoors with filtered air.",
            "outdoor_activity": "Avoid all non-essential outdoor travel and all outdoor physical exertion.",
            "mask_guidance": "N95/N99 respirator strictly required even for brief outdoor transit.",
            "indoor_air_guidance": "Seal window gaps, run HEPA purifier continuously in bedroom/living area.",
            "health_precautions": [
                "Follow your written asthma action plan closely.",
                "Seek prompt clinical care if rescue inhaler use increases or peak flow drops.",
            ],
        },
        "child_elderly": {
            "risk_level": "Very High",
            "headline": "High vulnerability; keep children and older adults indoors.",
            "outdoor_activity": "Cancel outdoor sports and prolonged walks; choose indoor play/light stretching.",
            "mask_guidance": "Fitted N95/KF94 mask for essential school/medical commutes.",
            "indoor_air_guidance": "Maintain clean indoor air: no smoking, candles, or dry sweeping; run purifier.",
            "health_precautions": [
                "Monitor blood pressure, chest discomfort, and wheezing in seniors with heart/lung disease.",
                "Include antioxidant-rich meals and adequate warm fluids.",
            ],
        },
        "outdoor_worker": {
            "risk_level": "High",
            "headline": "Hazardous prolonged exposure; enforce PPE and shift rotation.",
            "outdoor_activity": "Reduce heavy physical exertion outdoors; defer non-urgent outdoor tasks.",
            "mask_guidance": "Mandatory sealed N95/FFP2 (or P100 half-mask in industrial dust) throughout shift.",
            "indoor_air_guidance": "Take frequent breaks in enclosed, filtered indoor spaces.",
            "health_precautions": [
                "Pair workers to watch for breathlessness or fatigue.",
                "Prioritize morning/mid-day scheduling when stagnant inversion slightly lifts.",
            ],
        },
    },
    "Very Poor": {
        "general": {
            "risk_level": "Very High",
            "headline": "Very unhealthy air; avoid outdoor exertion and protect indoor spaces.",
            "outdoor_activity": "Stay indoors as much as possible; cancel all outdoor workouts and sports.",
            "mask_guidance": "Wear a certified, tight-seal N95/N99 respirator for any essential outdoor trip.",
            "indoor_air_guidance": "Seal doors/windows; run HEPA filtration on medium-high; keep A/C on recirculate.",
            "health_precautions": [
                "Avoid indoor combustion (gas stoves without exhaust, incense, candles).",
                "Work from home or reduce commute exposure where feasible.",
            ],
        },
        "asthma": {
            "risk_level": "Critical",
            "headline": "Severe respiratory hazard; strict indoor sheltering recommended.",
            "outdoor_activity": "Remain strictly indoors; reschedule non-urgent outdoor appointments.",
            "mask_guidance": "Properly fit-tested N95/N99 (valveless or source-control) if emergency travel is required.",
            "indoor_air_guidance": "Create a clean-air room with continuous HEPA filtration and sealed drafts.",
            "health_precautions": [
                "Check controller inhalers and nebulizer readiness; stay in touch with your clinician.",
                "Seek immediate medical attention for persistent dyspnea, chest pain, or cyanosis.",
            ],
        },
        "child_elderly": {
            "risk_level": "Critical",
            "headline": "High risk of respiratory and cardiac stress; keep indoors.",
            "outdoor_activity": "Suspend outdoor school recreation and morning walks entirely.",
            "mask_guidance": "Fitted N95/KF94 for unavoidable medical/school travel only.",
            "indoor_air_guidance": "Keep rooms closed, run air purifier, damp-wipe surfaces daily.",
            "health_precautions": [
                "Closely monitor infants, toddlers, and elderly cardiac/COPD patients.",
                "Keep emergency contact numbers and prescribed medications readily available.",
            ],
        },
        "outdoor_worker": {
            "risk_level": "Critical",
            "headline": "Unsuitable for sustained heavy outdoor labor without respiratory protection.",
            "outdoor_activity": "Postpone strenuous outdoor tasks or limit to short, rotated intervals.",
            "mask_guidance": "Mandatory N95/FFP2 or FFP3 respirator with tight facial seal checks.",
            "indoor_air_guidance": "Mandatory recovery breaks every 45 minutes inside a clean-air shelter.",
            "health_precautions": [
                "Screen workers with asthma or hypertension for indoor reassignment.",
                "Stop work immediately if experiencing wheezing, palpitations, or dizziness.",
            ],
        },
    },
    "Severe": {
        "general": {
            "risk_level": "Severe Emergency",
            "headline": "Public health emergency level; even healthy individuals are affected.",
            "outdoor_activity": "Remain indoors; avoid all outdoor activity and unnecessary travel.",
            "mask_guidance": "Certified N95/N99 respirator mandatory for any unavoidable brief outdoor step.",
            "indoor_air_guidance": "Seal all gaps with weather-stripping/towels; run HEPA purifiers continuously on high.",
            "health_precautions": [
                "Eliminate all indoor smoke/aerosol sources completely.",
                "Use tele-work/remote study options until AQI drops below Severe.",
            ],
        },
        "asthma": {
            "risk_level": "Emergency",
            "headline": "Extreme hazard for respiratory illness; strict clean-room sheltering.",
            "outdoor_activity": "Zero outdoor exposure; avoid even short walks in hallways/open parking.",
            "mask_guidance": "N99/FFP3 respirator if emergency transit is unavoidable.",
            "indoor_air_guidance": "Stay in a dedicated HEPA-filtered clean room with closed doors and sealed windows.",
            "health_precautions": [
                "Have emergency action plan and physician contact ready.",
                "Seek urgent medical evaluation at the earliest sign of breathing distress.",
            ],
        },
        "child_elderly": {
            "risk_level": "Emergency",
            "headline": "Severe risk for children and seniors; keep strictly indoors.",
            "outdoor_activity": "Cancel all outdoor activities, school commutes if remote option exists, and outdoor errands.",
            "mask_guidance": "Use tight-fitting N95/KF94 only for urgent medical trips.",
            "indoor_air_guidance": "Maintain clean indoor air with HEPA filtration and zero indoor dust generation.",
            "health_precautions": [
                "Monitor breathing rate, alertness, and cardiovascular symptoms closely.",
                "Keep prescribed oxygen/nebulizer/cardiac medications stocked and accessible.",
            ],
        },
        "outdoor_worker": {
            "risk_level": "Emergency",
            "headline": "Suspend non-essential outdoor work; high occupational health risk.",
            "outdoor_activity": "Halt non-essential outdoor operations; reassign outdoor staff indoors.",
            "mask_guidance": "If essential emergency duty is unavoidable, require fit-tested FFP3/N99 or P100 respirator.",
            "indoor_air_guidance": "Restrict shifts to brief essential interventions with clean-air recovery rooms.",
            "health_precautions": [
                "Conduct active symptom checks before and during shifts.",
                "Provide immediate medical support for cough, chest pain, or hypoxia symptoms.",
            ],
        },
    },
}


def analyze_hazardous_sources(pollutants: Optional[Dict[str, Optional[float]]] = None) -> Dict[str, Any]:
    """Assess hazardous components by origin: vehicular exhaust, factory/industrial emissions, particulate impurities, and smog."""
    pol = pollutants or {}

    def _val(k: str) -> Optional[float]:
        v = pol.get(k)
        return None if v is None else float(v)

    pm25 = _val("PM2.5")
    pm10 = _val("PM10")
    no2 = _val("NO2")
    co = _val("CO")
    so2 = _val("SO2")
    nh3 = _val("NH3")
    o3 = _val("O3")

    def _tier(ratio: float) -> str:
        if ratio >= 2.0:
            return "Critical"
        if ratio >= 1.0:
            return "High"
        if ratio >= 0.5:
            return "Elevated"
        return "Low"

    # 1. Vehicular & Traffic Exhaust (NO2 CPCB 24h limit=80, CO 8h limit=2.0 mg/m3)
    veh_ratio = max((no2 or 0.0) / 80.0, (co or 0.0) / 2.0)
    veh_tier = _tier(veh_ratio)

    # 2. Factories, Power Plants & Industrial Emissions (SO2 limit=80, NH3 limit=400)
    fac_ratio = max((so2 or 0.0) / 80.0, (nh3 or 0.0) / 400.0)
    fac_tier = _tier(fac_ratio)

    # 3. Suspended Air Impurities & Fine Aerosols (PM2.5 limit=60, PM10 limit=100)
    imp_ratio = max((pm25 or 0.0) / 60.0, (pm10 or 0.0) / 100.0)
    imp_tier = _tier(imp_ratio)

    # 4. Photochemical Smog / Secondary Ozone (O3 limit=100)
    o3_ratio = (o3 or 0.0) / 100.0
    o3_tier = _tier(o3_ratio)

    sources = [
        {
            "id": "particulates",
            "title": "Suspended Air Impurities & Dust",
            "pollutants": f"PM2.5: {pm25 if pm25 is not None else '—'} µg/m³ • PM10: {pm10 if pm10 is not None else '—'} µg/m³",
            "cpcb_limit": "PM2.5 ≤ 60 µg/m³ • PM10 ≤ 100 µg/m³",
            "risk_tier": imp_tier,
            "score_pct": min(100, round(imp_ratio * 50)),
            "mechanism": "Ultrafine soot, smoke, and road/construction dust penetrate deep into lung alveoli and enter the bloodstream.",
            "action": "Use certified N95/FFP2 masks outdoors, keep HEPA filtration active indoors, and wet-wipe dusty floors.",
        },
        {
            "id": "vehicles",
            "title": "Vehicular & Traffic Exhaust",
            "pollutants": f"NO₂: {no2 if no2 is not None else '—'} µg/m³ • CO: {co if co is not None else '—'} mg/m³",
            "cpcb_limit": "NO₂ ≤ 80 µg/m³ • CO ≤ 2.0 mg/m³",
            "risk_tier": veh_tier,
            "score_pct": min(100, round(veh_ratio * 50)),
            "mechanism": "Diesel/petrol tailpipe emissions inflame bronchial lining and CO reduces oxygen transport in congested traffic.",
            "action": "Avoid walking or jogging along busy roadways during peak rush hour; switch vehicle A/C to cabin recirculation.",
        },
        {
            "id": "factories",
            "title": "Factories & Industrial Plumes",
            "pollutants": f"SO₂: {so2 if so2 is not None else '—'} µg/m³ • NH₃: {nh3 if nh3 is not None else '—'} µg/m³",
            "cpcb_limit": "SO₂ ≤ 80 µg/m³ • NH₃ ≤ 400 µg/m³",
            "risk_tier": fac_tier,
            "score_pct": min(100, round(fac_ratio * 50)),
            "mechanism": "Coal combustion, brick kilns, and chemical stacks release acidic sulfurous gases that trigger rapid airway constriction.",
            "action": "Close windows facing industrial corridors during low-wind evenings; sensitive asthmatics should carry reliever inhalers.",
        },
        {
            "id": "smog",
            "title": "Photochemical Smog (Ozone)",
            "pollutants": f"O₃: {o3 if o3 is not None else '—'} µg/m³",
            "cpcb_limit": "O₃ ≤ 100 µg/m³",
            "risk_tier": o3_tier,
            "score_pct": min(100, round(o3_ratio * 50)),
            "mechanism": "Sunlight reacts with vehicle NOx and industrial VOCs to form oxidizing ground-level ozone that irritates airways.",
            "action": "Schedule outdoor errands before 11 AM or after sunset when UV-driven ozone levels subside.",
        },
    ]
    sources_sorted = sorted(sources, key=lambda s: s["score_pct"], reverse=True)
    return {
        "primary_hazard": sources_sorted[0]["title"],
        "sources": sources,
    }


def get_health_advisory(
    aqi_value: float,
    profile: str = "general",
    dominant_pollutant: Optional[str] = "PM2.5",
    city: Optional[str] = None,
    pollutants: Optional[Dict[str, Optional[float]]] = None,
) -> Dict[str, Any]:
    """Return structured personalized health advisory + hazardous component analysis."""
    clean_profile = profile if profile in PROFILE_LABELS else "general"
    category = assign_aqi_category(aqi_value) or "Moderate"
    cat_meta = CPCB_CATEGORY_META[category]
    rec = ADVISORY_MATRIX[category][clean_profile]

    dom_pol = dominant_pollutant if dominant_pollutant in POLLUTANT_NOTES else "PM2.5"
    hazards = analyze_hazardous_sources(pollutants)
    return {
        "city": city,
        "aqi": round(float(aqi_value)),
        "category": category,
        "color": cat_meta["color"],
        "cpcb_impact": cat_meta["impact"],
        "profile": clean_profile,
        "profile_label": PROFILE_LABELS[clean_profile],
        "dominant_pollutant": dom_pol,
        "pollutant_guidance": POLLUTANT_NOTES[dom_pol],
        "risk_level": rec["risk_level"],
        "headline": rec["headline"],
        "outdoor_activity": rec["outdoor_activity"],
        "mask_guidance": rec["mask_guidance"],
        "indoor_air_guidance": rec["indoor_air_guidance"],
        "health_precautions": rec["health_precautions"],
        "hazardous_sources": hazards,
        "disclaimer": DISCLAIMER_TEXT,
    }
