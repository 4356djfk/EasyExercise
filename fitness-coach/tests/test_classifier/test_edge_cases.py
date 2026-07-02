"""Known-case and boundary tests for the risk classifier."""
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from classifier.inference import RiskInference

KNOWN_CASES = [
    (
        {"age": 45, "bmi": 25.0, "injuries": ["lower_back"],
         "experience_years": 0, "cardiovascular_issue": False},
        {"force": "pull", "level": "intermediate", "mechanic": "compound",
         "equipment": "barbell", "primaryMuscles": ["lower back"],
         "secondaryMuscles": ["glutes", "hamstrings"], "category": "strength"},
        "high"
    ),
    (
        {"age": 40, "bmi": 30.0, "injuries": ["knee"],
         "experience_years": 0, "cardiovascular_issue": False},
        {"force": "push", "level": "intermediate", "mechanic": "compound",
         "equipment": "barbell", "primaryMuscles": ["quadriceps"],
         "secondaryMuscles": ["glutes"], "category": "strength"},
        "high"
    ),
    (
        {"age": 25, "bmi": 22.0, "injuries": [],
         "experience_years": 3, "cardiovascular_issue": False},
        {"force": "push", "level": "beginner", "mechanic": "isolation",
         "equipment": "dumbbell", "primaryMuscles": ["chest"],
         "secondaryMuscles": ["triceps"], "category": "strength"},
        "safe"
    ),
    (
        {"age": 35, "bmi": 33.0, "injuries": [],
         "experience_years": 0, "cardiovascular_issue": False},
        {"force": "push", "level": "intermediate", "mechanic": "compound",
         "equipment": "other", "primaryMuscles": ["quadriceps"],
         "secondaryMuscles": ["calves"], "category": "plyometrics"},
        "safe"
    ),
    (
        {"age": 60, "bmi": 24.0, "injuries": [],
         "experience_years": 5, "cardiovascular_issue": True},
        {"force": "static", "level": "beginner", "mechanic": "isolation",
         "equipment": "body only", "primaryMuscles": ["abdominals"],
         "secondaryMuscles": [], "category": "stretching"},
        "safe"
    ),
    (
        {"age": 30, "bmi": 23.0, "injuries": ["shoulder"],
         "experience_years": 1, "cardiovascular_issue": False},
        {"force": "push", "level": "intermediate", "mechanic": "isolation",
         "equipment": "dumbbell", "primaryMuscles": ["shoulders"],
         "secondaryMuscles": ["traps"], "category": "strength"},
        "high"
    ),
    (
        {"age": 22, "bmi": 21.0, "injuries": [],
         "experience_years": 0, "cardiovascular_issue": False},
        {"force": "push", "level": "expert", "mechanic": "compound",
         "equipment": "barbell", "primaryMuscles": ["chest"],
         "secondaryMuscles": ["shoulders"], "category": "powerlifting"},
        "caution"
    ),
    (
        {"age": 28, "bmi": 24.0, "injuries": [],
         "experience_years": 4, "cardiovascular_issue": False},
        {"force": "pull", "level": "intermediate", "mechanic": "compound",
         "equipment": "barbell", "primaryMuscles": ["lower back"],
         "secondaryMuscles": ["hamstrings"], "category": "strength"},
        "safe"
    ),
]


class TestKnownCases:
    @pytest.fixture(scope="class")
    def inference(self):
        return RiskInference(model_path="models/classifier.pt")

    @pytest.mark.parametrize("user,exercise,expected", KNOWN_CASES)
    def test_known_case(self, inference, user, exercise, expected):
        result = inference.predict(user, exercise)
        assert result["risk"] == expected, \
            f"Expected {expected}, got {result['risk']} (scores: {result['scores']})"


class TestBoundsAndExtremes:
    @pytest.fixture(scope="class")
    def inference(self):
        return RiskInference(model_path="models/classifier.pt")

    def test_extreme_age(self, inference):
        user = {"age": 90, "bmi": 24.0, "injuries": [],
                "experience_years": 0, "cardiovascular_issue": False}
        exercise = {"force": "push", "level": "expert", "mechanic": "compound",
                    "equipment": "barbell", "primaryMuscles": ["quadriceps"],
                    "secondaryMuscles": ["glutes"], "category": "strength"}
        result = inference.predict(user, exercise)
        assert result["risk"] in ["safe", "caution", "high"]

    def test_extreme_bmi(self, inference):
        user = {"age": 30, "bmi": 45.0, "injuries": [],
                "experience_years": 0, "cardiovascular_issue": False}
        exercise = {"force": "push", "level": "intermediate", "mechanic": "compound",
                    "equipment": "other", "primaryMuscles": ["quadriceps"],
                    "secondaryMuscles": ["calves"], "category": "plyometrics"}
        result = inference.predict(user, exercise)
        assert result["risk"] in ["safe", "caution", "high"]

    def test_multiple_injuries(self, inference):
        user = {"age": 50, "bmi": 28.0, "injuries": ["lower_back", "knee", "shoulder"],
                "experience_years": 0, "cardiovascular_issue": True}
        exercise = {"force": "pull", "level": "intermediate", "mechanic": "compound",
                    "equipment": "barbell", "primaryMuscles": ["lower back"],
                    "secondaryMuscles": ["hamstrings"], "category": "strength"}
        result = inference.predict(user, exercise)
        assert result["risk"] in ["safe", "caution", "high"]

    def test_no_equipment_safe(self, inference):
        user = {"age": 25, "bmi": 22.0, "injuries": [],
                "experience_years": 1, "cardiovascular_issue": False}
        exercise = {"force": "push", "level": "beginner", "mechanic": "compound",
                    "equipment": "body only", "primaryMuscles": ["chest"],
                    "secondaryMuscles": ["triceps"], "category": "strength"}
        result = inference.predict(user, exercise)
        assert result["risk"] == "safe"
