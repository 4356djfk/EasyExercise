import pytest
from fastapi.testclient import TestClient
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../src'))

os.environ["DEEPSEEK_API_KEY"] = os.environ.get("DEEPSEEK_API_KEY", "")

from api.main import app

client = TestClient(app)


class TestChat:
    def test_chat_returns_valid_response(self):
        payload = {
            "messages": [
                {"role": "bot", "content": "Here is your plan."},
                {"role": "user", "content": "Replace squats"}
            ],
            "current_plan": {
                "weekly_schedule": [{
                    "session": 1,
                    "exercises": [
                        {"name": "Barbell Squat", "sets": 3, "reps": "10", "notes": ""},
                        {"name": "Pushups", "sets": 3, "reps": "10", "notes": ""}
                    ]
                }]
            },
            "user_profile": {
                "age": 30, "weight": 75, "height": 175, "injury_history": [],
                "goal": "fitness", "equipment": ["body only"], "experience_level": "beginner"
            }
        }
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "plan" in data
        assert "weekly_schedule" in data["plan"]
        assert "risk_assessment" in data["plan"]

    def test_chat_validation_rejects_missing_plan(self):
        payload = {
            "messages": [],
            "user_profile": {
                "age": 30, "weight": 75, "height": 175, "injury_history": [],
                "goal": "fitness", "equipment": [], "experience_level": "beginner"
            }
        }
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == 422
