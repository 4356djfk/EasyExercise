import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from orchestrator.pipeline import Orchestrator
from orchestrator.action_registry import ActionRegistry
from classifier.inference import RiskInference
from llm.deepseek_client import DeepSeekClient


class TestOrchestrator:
    @pytest.fixture
    def orchestrator(self):
        registry = ActionRegistry(data_dir="data")
        inference = RiskInference(model_path="models/classifier.pt")
        llm = DeepSeekClient()
        return Orchestrator(registry, inference, llm)

    @pytest.fixture
    def sample_user(self):
        return {"age": 30, "weight": 75, "height": 175, "injury_history": [],
                "equipment": ["body only"], "experience_level": "beginner",
                "goal": "general fitness"}

    @pytest.fixture
    def sample_prefs(self):
        return {"duration_weeks": 4, "sessions_per_week": 3}

    def test_generate_plan_returns_valid_structure(self, orchestrator, sample_user, sample_prefs):
        result = orchestrator.generate_plan(sample_user, sample_prefs)
        assert "plan" in result
        assert "risk_assessment" in result["plan"]
        assert "weekly_schedule" in result["plan"]
        assert "action_scores" in result["plan"]["risk_assessment"]
        assert "replaced_actions" in result["plan"]["risk_assessment"]
        assert result["plan"]["risk_assessment"]["overall_risk"] in ["safe", "caution", "high"]
