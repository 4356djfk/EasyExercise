import pytest
from fastapi.testclient import TestClient
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from api.main import app

client = TestClient(app)


class TestAPI:
    def test_health_check(self):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_list_actions(self):
        response = client.get("/api/v1/actions")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] > 800

    def test_training_plan_generation(self):
        payload = {
            "user": {"age": 30, "weight": 75, "height": 175, "injury_history": [],
                     "goal": "general fitness", "equipment": ["body only"],
                     "experience_level": "beginner"},
            "preferences": {"duration_weeks": 4, "sessions_per_week": 3}
        }
        response = client.post("/api/v1/training-plan", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "plan" in data
        assert "risk_assessment" in data["plan"]

    def test_training_plan_with_injury(self):
        payload = {
            "user": {"age": 45, "weight": 80, "height": 170,
                     "injury_history": ["lower_back"],
                     "goal": "rehabilitation", "equipment": ["body only", "dumbbell"],
                     "experience_level": "beginner"},
            "preferences": {"duration_weeks": 4, "sessions_per_week": 2}
        }
        response = client.post("/api/v1/training-plan", json=payload)
        assert response.status_code == 200

    def test_validation_rejects_invalid_age(self):
        payload = {
            "user": {"age": 5, "weight": 75, "height": 175, "injury_history": [],
                     "goal": "fitness", "equipment": [], "experience_level": "beginner"},
            "preferences": {}
        }
        response = client.post("/api/v1/training-plan", json=payload)
        assert response.status_code == 422
