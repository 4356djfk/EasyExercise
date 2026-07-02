import json
import pytest
import sys
import os
from unittest.mock import Mock, MagicMock
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from orchestrator.agent import FitnessAgent, AgentResult, AGENT_SYSTEM_PROMPT
from orchestrator.conversation import ConversationManager
from orchestrator.tools import ToolExecutor, ALL_TOOLS


def _make_response(content=None, tool_calls=None, finish_reason="stop"):
    """Build a DeepSeek-style API response dict."""
    msg = {"role": "assistant"}
    if content:
        msg["content"] = content
    if tool_calls:
        msg["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
    return {
        "id": "test-id",
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {"total_tokens": 100},
    }


class TestConversationManager:
    def test_initializes_with_system_prompt(self):
        conv = ConversationManager("test prompt")
        msgs = conv.get_messages()
        assert len(msgs) == 1
        assert msgs[0]["role"] == "system"
        assert msgs[0]["content"] == "test prompt"

    def test_adds_user_message(self):
        conv = ConversationManager("test prompt")
        conv.add_user_message("hello")
        msgs = conv.get_messages()
        assert msgs[1]["role"] == "user"
        assert msgs[1]["content"] == "hello"

    def test_adds_assistant_message(self):
        conv = ConversationManager("test prompt")
        conv.add_assistant_message({"role": "assistant", "content": "hi"})
        msgs = conv.get_messages()
        assert msgs[1]["role"] == "assistant"

    def test_adds_tool_result(self):
        conv = ConversationManager("test prompt")
        conv.add_tool_result("call_123", '{"result": "ok"}')
        msgs = conv.get_messages()
        assert msgs[1]["role"] == "tool"
        assert msgs[1]["tool_call_id"] == "call_123"

    def test_set_plan_context_replaces_previous(self):
        conv = ConversationManager("test prompt")
        conv.set_plan_context({"weekly_schedule": [1, 2, 3]})
        first_count = len(conv.get_messages())
        conv.set_plan_context({"weekly_schedule": [4, 5]})
        # Should replace, not append
        assert len(conv.get_messages()) == first_count

    def test_trims_when_over_limit(self):
        conv = ConversationManager("test prompt")
        for i in range(50):
            conv.add_user_message(f"msg {i}")
        msgs = conv.get_messages()
        # system + max 40 others
        assert len(msgs) <= 41


class TestToolExecutor:
    @pytest.fixture
    def executor(self):
        registry = Mock()
        registry.exercises = [
            {"name": "Pushups", "primaryMuscles": ["chest"], "equipment": "body only",
             "level": "beginner", "category": "strength", "force": "push",
             "secondaryMuscles": [], "mechanic": "compound", "instructions": [],
             "images": []},
            {"name": "Barbell Deadlift", "primaryMuscles": ["lower back"],
             "equipment": "barbell", "level": "intermediate", "category": "strength",
             "force": "pull", "secondaryMuscles": [], "mechanic": "compound",
             "instructions": [], "images": []},
        ]
        registry.find_by_name = lambda name: next(
            (e for e in registry.exercises if e["name"].lower() == name.lower().replace("_", " ")),
            None
        )
        registry.fuzzy_find = lambda name: registry.find_by_name(name)
        registry.get_by_muscle = lambda muscle: [
            e for e in registry.exercises if muscle in e.get("primaryMuscles", [])
        ]

        inference = Mock()
        inference.predict = lambda user, ex: {
            "risk": "safe", "probability": 0.1,
            "scores": {"safe": 0.85, "caution": 0.1, "high": 0.05}
        }

        safety_filter = Mock()
        safety_filter.filter_weekly_plan = lambda user, plan: (plan, [])
        safety_filter.registry = registry
        safety_filter.inference = inference

        return ToolExecutor(registry, inference, safety_filter)

    def test_search_exercises_by_muscle(self, executor):
        result = json.loads(executor.dispatch("search_exercises", {"muscle": "chest"}))
        assert result["count"] == 1
        assert result["exercises"][0]["name"] == "Pushups"

    def test_search_exercises_by_equipment(self, executor):
        result = json.loads(executor.dispatch("search_exercises", {"equipment": "barbell"}))
        assert result["count"] == 1
        assert result["exercises"][0]["name"] == "Barbell Deadlift"

    def test_search_exercises_empty_result(self, executor):
        result = json.loads(executor.dispatch("search_exercises", {"muscle": "nonexistent"}))
        assert result["count"] == 0

    def test_check_risk_found(self, executor):
        result = json.loads(executor.dispatch("check_risk", {"exercise_name": "Pushups"}))
        assert result["risk"] == "safe"
        assert "probability" in result

    def test_check_risk_not_found(self, executor):
        result = json.loads(executor.dispatch("check_risk", {"exercise_name": "Unknown"}))
        assert "error" in result

    def test_get_exercise_details(self, executor):
        result = json.loads(executor.dispatch("get_exercise_details", {"exercise_name": "Pushups"}))
        assert result["name"] == "Pushups"
        assert "instructions" in result

    def test_get_user_profile(self, executor):
        executor.user_profile = {"age": 30, "goal": "增肌"}
        result = json.loads(executor.dispatch("get_user_profile", {}))
        assert result["user_profile"]["age"] == 30

    def test_update_user_profile(self, executor):
        result = json.loads(executor.dispatch("update_user_profile", {"age": 35, "goal": "减脂"}))
        assert "updated_fields" in result
        assert executor.user_profile["age"] == 35

    def test_generate_training_plan(self, executor):
        plan = {
            "sessions_per_week": 2,
            "weekly_schedule": [
                {"session": 1, "focus": "全身", "exercises": [
                    {"name": "Pushups", "sets": 3, "reps": "10-12", "notes": "保持姿势"}
                ]}
            ],
            "message": "开始训练吧！"
        }
        result = json.loads(executor.dispatch("generate_training_plan", plan))
        assert result["status"] == "ok"
        assert "plan" in result

    def test_modify_plan_add_exercise(self, executor):
        executor._current_plan = {
            "weekly_schedule": [{"session": 1, "focus": "全身", "exercises": []}]
        }
        actions = [{"type": "add", "muscle": "chest", "count": 1, "session": 1}]
        result = json.loads(executor.dispatch("modify_plan", {"actions": actions}))
        assert result["status"] == "ok"

    def test_get_current_plan(self, executor):
        executor._current_plan = {"weekly_schedule": [{"session": 1}]}
        result = json.loads(executor.dispatch("get_current_plan", {}))
        assert "weekly_schedule" in result["current_plan"]


class TestFitnessAgent:
    @pytest.fixture
    def agent_components(self):
        registry = Mock()
        registry.exercises = [
            {"name": "Pushups", "primaryMuscles": ["chest"], "equipment": "body only",
             "level": "beginner", "category": "strength", "force": "push",
             "secondaryMuscles": [], "mechanic": "compound", "instructions": [],
             "images": ["Pushups/0.jpg"]},
        ]
        registry.find_by_name = Mock(return_value=registry.exercises[0])
        registry.fuzzy_find = Mock(return_value=registry.exercises[0])
        registry.get_by_muscle = Mock(return_value=registry.exercises)

        inference = Mock()
        inference.predict = Mock(return_value={
            "risk": "safe", "probability": 0.05,
            "scores": {"safe": 0.9, "caution": 0.07, "high": 0.03}
        })

        safety_filter = Mock()
        safety_filter.filter_weekly_plan = lambda user, plan: (plan, [])
        safety_filter.registry = registry
        safety_filter.inference = inference

        llm_client = Mock()
        return registry, inference, safety_filter, llm_client

    def test_agent_responds_without_tools(self, agent_components):
        registry, inference, safety_filter, llm = agent_components
        llm.chat_completion = Mock(return_value=_make_response(
            content="你好！我是你的健身教练，请告诉我你的基本情况吧！"
        ))

        agent = FitnessAgent(llm, registry, inference, safety_filter)
        result = agent.run({"goal": "增肌"})

        assert isinstance(result, AgentResult)
        assert "健身教练" in result.message
        assert result.turns == 1
        assert result.mode == "agent"

    def test_agent_calls_tool_then_responds(self, agent_components):
        registry, inference, safety_filter, llm = agent_components

        call_count = [0]

        def mock_response(messages, tools, tool_choice, max_tokens, temperature):
            call_count[0] += 1
            if call_count[0] == 1:
                return _make_response(tool_calls=[{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search_exercises", "arguments": '{"muscle":"chest"}'}
                }])
            else:
                return _make_response(content="根据搜索结果，我推荐俯卧撑，这是很好的胸部训练动作！")

        llm.chat_completion = mock_response

        agent = FitnessAgent(llm, registry, inference, safety_filter)
        result = agent.run({"goal": "增肌"})

        assert result.turns == 2
        assert "俯卧撑" in result.message

    def test_agent_max_turns_limit(self, agent_components):
        registry, inference, safety_filter, llm = agent_components

        def always_tool_calls(messages, tools, tool_choice, max_tokens, temperature):
            return _make_response(tool_calls=[{
                "id": f"call_x",
                "type": "function",
                "function": {"name": "get_user_profile", "arguments": "{}"}
            }])

        llm.chat_completion = always_tool_calls

        agent = FitnessAgent(llm, registry, inference, safety_filter, max_turns=3)
        result = agent.run({})

        assert result.turns == 3
        assert "尽力" in result.message

    def test_agent_runs_with_empty_profile(self, agent_components):
        registry, inference, safety_filter, llm = agent_components
        llm.chat_completion = Mock(return_value=_make_response(
            content="请告诉我你的年龄和健身目标！"
        ))

        agent = FitnessAgent(llm, registry, inference, safety_filter)
        result = agent.run({})

        assert result.turns == 1
        assert len(result.message) > 0

    def test_agent_system_prompt_references_tools(self):
        assert "search_exercises" in AGENT_SYSTEM_PROMPT
        assert "check_risk" in AGENT_SYSTEM_PROMPT
        assert "generate_training_plan" in AGENT_SYSTEM_PROMPT
        assert "modify_plan" in AGENT_SYSTEM_PROMPT
        assert "update_user_profile" in AGENT_SYSTEM_PROMPT

    def test_all_tools_have_function_name(self):
        for tool in ALL_TOOLS:
            assert tool["type"] == "function"
            assert "name" in tool["function"]
            assert "parameters" in tool["function"]
