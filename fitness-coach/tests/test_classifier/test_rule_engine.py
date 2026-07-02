import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from classifier.data.rule_engine import RuleEngine, RiskLabel


class TestRuleEngine:
    @pytest.fixture
    def engine(self):
        return RuleEngine()

    @pytest.fixture
    def user_low_back_injury(self):
        return {"age": 40, "bmi": 25.0, "injuries": ["lower_back"],
                "experience_years": 0, "cardiovascular_issue": False}

    @pytest.fixture
    def user_obese(self):
        return {"age": 30, "bmi": 33.0, "injuries": [],
                "experience_years": 1, "cardiovascular_issue": False}

    @pytest.fixture
    def user_advanced(self):
        return {"age": 28, "bmi": 23.0, "injuries": [],
                "experience_years": 3, "cardiovascular_issue": False}

    @pytest.fixture
    def deadlift(self):
        return {"id": "Barbell_Deadlift", "primaryMuscles": ["lower back"],
                "secondaryMuscles": ["glutes", "hamstrings"], "mechanic": "compound",
                "level": "intermediate", "category": "strength", "equipment": "barbell", "force": "pull"}

    @pytest.fixture
    def pushups(self):
        return {"id": "Pushups", "primaryMuscles": ["chest"],
                "secondaryMuscles": ["triceps", "shoulders"], "mechanic": "compound",
                "level": "beginner", "category": "strength", "equipment": "body only", "force": "push"}

    @pytest.fixture
    def box_jumps(self):
        return {"id": "Box_Jumps", "primaryMuscles": ["quadriceps"],
                "secondaryMuscles": ["calves", "glutes"], "mechanic": "compound",
                "level": "intermediate", "category": "plyometrics", "equipment": "other", "force": "push"}

    def test_lower_back_injury_deadlift_high_risk(self, engine, user_low_back_injury, deadlift):
        assert engine.evaluate(user_low_back_injury, deadlift) == RiskLabel.HIGH

    def test_lower_back_injury_pushups_safe(self, engine, user_low_back_injury, pushups):
        assert engine.evaluate(user_low_back_injury, pushups) == RiskLabel.SAFE

    def test_obese_plyometrics_caution(self, engine, user_obese, box_jumps):
        assert engine.evaluate(user_obese, box_jumps) == RiskLabel.CAUTION

    def test_advanced_user_compound_safe(self, engine, user_advanced, deadlift):
        assert engine.evaluate(user_advanced, deadlift) == RiskLabel.SAFE

    def test_knee_injury_quad_compound_high_risk(self, engine):
        user = {"age": 35, "bmi": 24.0, "injuries": ["knee"],
                "experience_years": 0, "cardiovascular_issue": False}
        action = {"id": "Barbell_Squat", "primaryMuscles": ["quadriceps"],
                  "mechanic": "compound", "level": "intermediate",
                  "category": "strength", "equipment": "barbell", "force": "push"}
        assert engine.evaluate(user, action) == RiskLabel.HIGH

    def test_unknown_label_returns_safe(self, engine, user_advanced, pushups):
        assert engine.evaluate(user_advanced, pushups) == RiskLabel.SAFE

    def test_generate_dataset(self, engine, deadlift, pushups, box_jumps):
        users = [
            {"age": 40, "bmi": 25.0, "injuries": ["lower_back"], "experience_years": 0, "cardiovascular_issue": False},
            {"age": 30, "bmi": 33.0, "injuries": [], "experience_years": 1, "cardiovascular_issue": False},
        ]
        exercises = [deadlift, pushups, box_jumps]
        dataset = engine.generate_dataset(users, exercises)
        assert len(dataset) == 6
        for row in dataset:
            assert "user" in row
            assert "exercise_id" in row
            assert "label" in row
            assert row["label"] in [0, 1, 2]
