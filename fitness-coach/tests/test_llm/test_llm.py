import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from llm.prompt_templates import SYSTEM_PROMPT, build_user_prompt
from llm.plan_parser import parse_plan_response


class TestPromptTemplates:
    def test_system_prompt_not_empty(self):
        assert len(SYSTEM_PROMPT) > 100

    def test_user_prompt_contains_key_info(self):
        user = {"age": 35, "weight": 80, "height": 175,
                "injury_history": ["lower_back"],
                "goal": "build muscle",
                "equipment": ["dumbbell"],
                "experience_level": "beginner"}
        prefs = {"duration_weeks": 4, "sessions_per_week": 3}
        prompt = build_user_prompt(user, prefs)
        assert "35" in prompt
        assert "dumbbell" in prompt
        assert "lower back" in prompt


class TestPlanParser:
    def test_parse_valid_json(self):
        response = '```json\n{\n    "exercises": [\n        {"name": "Dumbbell Bench Press", "sets": 3, "reps": "10-12", "notes": "Control descent"},\n        {"name": "Dumbbell Row", "sets": 3, "reps": "10-12", "notes": "Keep back straight"}\n    ]\n}\n```'
        result = parse_plan_response(response)
        assert len(result) == 2
        assert result[0]["name"] == "Dumbbell Bench Press"

    def test_parse_missing_json_returns_empty(self):
        result = parse_plan_response("No exercises here")
        assert result == []

    def test_parse_extracts_exercises_field(self):
        response = '{"exercises": [{"name": "Pushups", "sets": 3, "reps": "15", "notes": ""}]}'
        result = parse_plan_response(response)
        assert len(result) == 1
        assert result[0]["sets"] == 3
