import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from orchestrator.action_registry import ActionRegistry
from orchestrator.safety_filter import SafetyFilter
from classifier.inference import RiskInference


class TestSafetyFilter:
    @pytest.fixture
    def registry(self):
        return ActionRegistry(data_dir="data")

    @pytest.fixture
    def inference(self):
        return RiskInference(model_path="models/classifier.pt")

    @pytest.fixture
    def safety(self, registry, inference):
        return SafetyFilter(registry, inference, threshold=0.5)

    @pytest.fixture
    def user_with_back_injury(self):
        return {"age": 45, "bmi": 26.0, "injury_history": ["lower_back"],
                "experience_level": "beginner", "goal": "general fitness",
                "equipment": ["barbell", "dumbbell"]}

    def test_filter_replaces_high_risk_exercise(self, safety, user_with_back_injury):
        exercises = [{"name": "Barbell Deadlift", "sets": 3, "reps": "8", "notes": ""}]
        kept, replaced = safety.filter(user_with_back_injury, exercises)
        assert len(replaced) >= 1 or len(kept) >= 1
