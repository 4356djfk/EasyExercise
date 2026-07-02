import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from classifier.inference import RiskInference


class TestRiskInference:
    @pytest.fixture
    def infer(self):
        return RiskInference(model_path="models/classifier.pt")

    def test_predict_single(self, infer):
        user = {"age": 40, "bmi": 25.0, "injuries": ["lower_back"],
                "experience_years": 0, "cardiovascular_issue": False}
        exercise = {"force": "pull", "level": "intermediate", "mechanic": "compound",
                    "equipment": "barbell", "primaryMuscles": ["lower back"],
                    "secondaryMuscles": ["glutes", "hamstrings"], "category": "strength"}
        result = infer.predict(user, exercise)
        assert "risk" in result
        assert "probability" in result
        assert result["risk"] in ["safe", "caution", "high"]
        assert 0 <= result["probability"] <= 1

    def test_predict_batch(self, infer):
        user = {"age": 25, "bmi": 22.0, "injuries": [],
                "experience_years": 3, "cardiovascular_issue": False}
        exercises = [
            {"force": "push", "level": "beginner", "mechanic": "isolation",
             "equipment": "dumbbell", "primaryMuscles": ["chest"],
             "secondaryMuscles": ["triceps"], "category": "strength"},
            {"force": "pull", "level": "intermediate", "mechanic": "compound",
             "equipment": "barbell", "primaryMuscles": ["lower back"],
             "secondaryMuscles": ["glutes"], "category": "strength"},
        ]
        results = infer.predict_batch(user, exercises)
        assert len(results) == 2
        for r in results:
            assert "risk" in r
            assert "probability" in r
