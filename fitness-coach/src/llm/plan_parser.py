import json
import logging
import re
from typing import Any


def _normalize(data: dict) -> dict[str, Any]:
    """Ensure the result always has 'weekly_plan', wrapping old-format 'exercises' if needed."""
    if "weekly_plan" in data:
        return {"weekly_plan": data["weekly_plan"], "message": data.get("message", "")}
    if "exercises" in data:
        return {
            "weekly_plan": [{"session": 1, "focus": "全身训练", "exercises": data["exercises"]}],
            "message": data.get("message", ""),
        }
    return {"weekly_plan": [], "message": ""}


def parse_plan_response(response: str) -> dict[str, Any]:
    # Strategy 1: extract ```json ... ``` fence
    match = re.search(r"```json\s*([\s\S]*?)\s*```", response)
    if match:
        try:
            data = json.loads(match.group(1))
            if isinstance(data, dict):
                return _normalize(data)
            if isinstance(data, list):
                return {"weekly_plan": [{"session": 1, "focus": "全身训练", "exercises": data}], "message": ""}
        except json.JSONDecodeError:
            pass

    # Strategy 2: find the outermost JSON object { ... }
    obj_match = re.search(r"\{[\s\S]*\}", response)
    if obj_match:
        try:
            data = json.loads(obj_match.group(0))
            if isinstance(data, dict):
                return _normalize(data)
        except json.JSONDecodeError:
            pass

    # Strategy 3: try parsing the entire response as JSON
    try:
        data = json.loads(response)
        if isinstance(data, dict):
            return _normalize(data)
        if isinstance(data, list):
            return {"weekly_plan": [{"session": 1, "focus": "全身训练", "exercises": data}], "message": ""}
    except json.JSONDecodeError:
        pass

    logging.warning("Failed to parse LLM response. Raw (first 500 chars): %s", response[:500])
    return {"weekly_plan": [], "message": ""}
