"""End-to-end verification suite for AirSense CPCB engine, database, ML models, SHAP, and FastAPI."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi.testclient import TestClient

from airsense.api.main import app
from airsense.src.advisory import get_health_advisory
from airsense.src.aqi import assign_aqi_category, compute_cpcb_aqi, compute_sub_index


def test_cpcb_subindices_and_categories():
    assert compute_sub_index("PM2.5", 30.0) == 50.0
    assert compute_sub_index("PM2.5", 60.0) == 100.0
    assert compute_sub_index("PM2.5", 90.0) == 200.0
    assert compute_sub_index("PM2.5", 120.0) == 300.0
    assert assign_aqi_category(48) == "Good"
    assert assign_aqi_category(95) == "Satisfactory"
    assert assign_aqi_category(175) == "Moderate"
    assert assign_aqi_category(260) == "Poor"
    assert assign_aqi_category(350) == "Very Poor"
    assert assign_aqi_category(440) == "Severe"

    res = compute_cpcb_aqi({"PM2.5": 95.0, "PM10": 110.0, "NO2": 40.0, "CO": 1.0})
    assert res["dominant_pollutant"] == "PM2.5"
    assert res["category"] == "Poor"
    assert res["cpcb_criteria_met"] is True


def test_advisory_matrix():
    adv = get_health_advisory(320, profile="asthma", dominant_pollutant="PM2.5", city="Delhi")
    assert adv["category"] == "Very Poor"
    assert "not medical advice" in adv["disclaimer"].lower()
    assert len(adv["health_precautions"]) >= 1


def test_fastapi_endpoints():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        cities = client.get("/cities")
        assert cities.status_code == 200
        assert cities.json()["count"] == 26

        cur = client.get("/current?city=Delhi&source=cams")
        assert cur.status_code == 200
        assert cur.json()["aqi"] > 0
        assert "hazardous_sources" in cur.json()
        assert len(cur.json()["hazardous_sources"]["sources"]) == 4

        custom_loc = client.get("/current?city=Pune&lat=18.52&lon=73.85&source=cams")
        assert custom_loc.status_code == 200
        assert custom_loc.json()["city"] == "Pune"
        assert custom_loc.json()["aqi"] > 0

        custom_fc = client.get("/forecast?city=Pune&lat=18.52&lon=73.85&model=xgboost&source=cams")
        assert custom_fc.status_code == 200
        assert custom_fc.json()["forecast_24h"]["aqi"] >= 0
        assert custom_fc.json()["forecast_48h"]["aqi"] >= 0
        assert "aqi_change_analysis" in custom_fc.json()
        assert len(custom_fc.json()["aqi_change_analysis"]["observed_change"]["reasons"]) >= 1

        for model_name in ["xgboost", "rf", "lstm", "persistence"]:
            fc = client.get(f"/forecast?city=Delhi&model={model_name}&source=cams")
            assert fc.status_code == 200
            body = fc.json()
            assert body["forecast_24h"]["aqi"] >= 0
            assert body["forecast_48h"]["aqi"] >= 0
            assert len(body["cams_48h_curve"]) == 9

        exp = client.get("/explain?city=Delhi&horizon=24h&source=cams")
        assert exp.status_code == 200
        assert len(exp.json()["top_drivers"]) >= 5
        assert len(exp.json()["narrative"]) > 15

        adv = client.post("/advisory", json={"city": "Delhi", "aqi": 240, "profile": "outdoor_worker", "source": "cams"})
        assert adv.status_code == 200
        assert adv.json()["category"] == "Poor"
        assert "hazardous_sources" in adv.json()

        calc = client.post("/calculate-aqi", json={"pm25": 75, "pm10": 120, "no2": 50})
        assert calc.status_code == 200
        assert calc.json()["aqi"] == 150.0

        trends = client.get("/trends?city=Delhi&days=180")
        assert trends.status_code == 200
        assert len(trends.json()["series"]) > 50

        grid = client.get("/cams-grid?scope=india&step=0")
        assert grid.status_code == 200
        assert len(grid.json()["points"]) > 1000

        ev = client.get("/evaluation")
        assert ev.status_code == 200
        assert "summary_tables" in ev.json()["evaluation"]

        fb = client.post(
            "/feedback",
            json={
                "city": "Delhi",
                "profile": "general",
                "usefulness_rating": 5,
                "clarity_rating": 5,
                "trust_rating": 5,
                "would_use_daily": "Yes",
                "comments": "Automated integration verification check.",
            },
        )
        assert fb.status_code == 200
        assert fb.json()["status"] == "saved"
