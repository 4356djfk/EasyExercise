"""Tool definitions (OpenAI function-calling JSON schema) and executors.

Each tool has a TOOL_* constant (the JSON schema sent to the LLM) and an
_exec_* function (invoked by the agent loop when the LLM calls the tool).

The ToolExecutor class binds the executors to runtime dependencies
(ActionRegistry, RiskInference, SafetyFilter) and dispatches tool calls.
"""

import json
from typing import Any

# ──────────────────────────────────────────────────────────────────────
# Tool JSON Schemas
# ──────────────────────────────────────────────────────────────────────

TOOL_SEARCH_EXERCISES = {
    "type": "function",
    "function": {
        "name": "search_exercises",
        "description": (
            "Search the exercise database by muscle group, equipment, difficulty level, "
            "or keyword. Returns matching exercises with name, primary muscles, equipment, "
            "and level. Use this BEFORE building a plan to find appropriate exercises."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "muscle": {
                    "type": "string",
                    "description": "Primary muscle group (e.g., 'chest', 'quadriceps', 'biceps'). Optional."
                },
                "equipment": {
                    "type": "string",
                    "description": "Equipment type (e.g., 'dumbbell', 'body only', 'barbell'). Optional."
                },
                "level": {
                    "type": "string",
                    "enum": ["beginner", "intermediate", "expert"],
                    "description": "Difficulty level. Optional."
                },
                "keyword": {
                    "type": "string",
                    "description": "Free-text keyword to search in exercise names. Optional."
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results (default 20, max 50).",
                    "default": 20,
                },
            },
            "required": [],
        },
    },
}

TOOL_CHECK_RISK = {
    "type": "function",
    "function": {
        "name": "check_risk",
        "description": (
            "Evaluate injury risk of a specific exercise for the current user using "
            "a deep learning classifier. Returns risk level (safe/caution/high), probability, "
            "and detailed scores. ALWAYS call this before recommending exercises to a user "
            "with injury history."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "exercise_name": {
                    "type": "string",
                    "description": "Exact English exercise name (e.g., 'Barbell Deadlift')."
                },
            },
            "required": ["exercise_name"],
        },
    },
}

TOOL_GET_EXERCISE_DETAILS = {
    "type": "function",
    "function": {
        "name": "get_exercise_details",
        "description": (
            "Get complete details for an exercise including step-by-step instructions, "
            "primary/secondary muscles, equipment, difficulty level, and image paths. "
            "Use when the user asks 'how do I do X?' or wants to understand an exercise."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "exercise_name": {
                    "type": "string",
                    "description": "Exact English exercise name."
                },
            },
            "required": ["exercise_name"],
        },
    },
}

TOOL_GENERATE_PLAN = {
    "type": "function",
    "function": {
        "name": "generate_training_plan",
        "description": (
            "Generate a structured weekly training plan. The plan is automatically "
            "safety-filtered (high-risk exercises are replaced). Only call this AFTER "
            "you have gathered sufficient user info AND searched for appropriate exercises "
            "with search_exercises and checked risks with check_risk for users with injuries."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "sessions_per_week": {
                    "type": "integer",
                    "description": "Number of training sessions per week (1-7)."
                },
                "weekly_schedule": {
                    "type": "array",
                    "description": "Training plan: array of session objects.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "session": {"type": "integer"},
                            "focus": {"type": "string", "description": "Chinese focus (e.g., '推 (胸/肩/三头)')."},
                            "exercises": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "name": {"type": "string", "description": "Exact English exercise name."},
                                        "sets": {"type": "integer"},
                                        "reps": {"type": "string", "description": "e.g., '10-12' or '15-20'."},
                                        "notes": {"type": "string", "description": "Form cues in Chinese."},
                                    },
                                    "required": ["name", "sets", "reps", "notes"],
                                },
                            },
                        },
                        "required": ["session", "focus", "exercises"],
                    },
                },
                "message": {
                    "type": "string",
                    "description": "Enthusiastic Chinese greeting/explanation (80-150 chars)."
                },
            },
            "required": ["sessions_per_week", "weekly_schedule", "message"],
        },
    },
}

TOOL_MODIFY_PLAN = {
    "type": "function",
    "function": {
        "name": "modify_plan",
        "description": (
            "Modify the current training plan. Supports three action types:\n"
            '- "replace": swap an exercise for a safer/more suitable alternative\n'
            '- "add": add exercises to a session targeting a specific muscle\n'
            '- "remove": remove an exercise from a session\n'
            "Multiple actions in one call. The modified plan is auto safety-filtered."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["replace", "add", "remove"]},
                            "target": {"type": "string", "description": "Exercise name for replace/remove."},
                            "muscle": {"type": "string", "description": "Muscle group for 'add' action."},
                            "count": {"type": "integer", "description": "Number of exercises to add (for 'add')."},
                            "session": {"type": "integer", "description": "Training session (1-indexed)."},
                            "reason": {"type": "string", "description": "Brief reason for modification."},
                        },
                        "required": ["type"],
                    },
                },
            },
            "required": ["actions"],
        },
    },
}

TOOL_GET_USER_PROFILE = {
    "type": "function",
    "function": {
        "name": "get_user_profile",
        "description": "Retrieve the current user profile (age, injuries, equipment, goal, etc.).",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

TOOL_UPDATE_USER_PROFILE = {
    "type": "function",
    "function": {
        "name": "update_user_profile",
        "description": (
            "Update fields in the user profile as new info is gathered through "
            "conversation. Only update fields the user has explicitly stated."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "age": {"type": "integer"},
                "weight": {"type": "number"},
                "height": {"type": "number"},
                "goal": {"type": "string"},
                "experience_level": {"type": "string", "enum": ["beginner", "intermediate", "expert"]},
                "equipment": {"type": "array", "items": {"type": "string"}},
                "injury_history": {"type": "array", "items": {"type": "string"}},
            },
            "required": [],
        },
    },
}

TOOL_GET_CURRENT_PLAN = {
    "type": "function",
    "function": {
        "name": "get_current_plan",
        "description": "Retrieve the current training plan (if one exists) to inspect or modify it.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

TOOL_SEARCH_KNOWLEDGE_BASE = {
    "type": "function",
    "function": {
        "name": "search_knowledge_base",
        "description": (
            "搜索健身知识库，涵盖运动科学、伤病康复、训练方法、营养、常见误区等主题。"
            "当用户询问专业问题（如'腰突能不能练深蹲''蛋白质吃多少''平台期怎么突破'）时，"
            "先用此工具检索相关知识，再结合用户的具体情况给出回答。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "用中文描述要查询的问题或关键词，如'腰椎间盘突出 训练 禁忌'"
                },
                "category": {
                    "type": "string",
                    "enum": ["injury_rehab", "training", "nutrition", "science", "myth", "all"],
                    "description": "按类别过滤：injury_rehab(伤病康复), training(训练方法), nutrition(营养), science(运动科学), myth(常见误区), all(全部)",
                    "default": "all",
                },
                "top_k": {
                    "type": "integer",
                    "description": "返回最相关的几条知识（默认3，最多5）",
                    "default": 3,
                },
            },
            "required": ["query"],
        },
    },
}

ALL_TOOLS = [
    TOOL_SEARCH_EXERCISES,
    TOOL_CHECK_RISK,
    TOOL_GET_EXERCISE_DETAILS,
    TOOL_GENERATE_PLAN,
    TOOL_MODIFY_PLAN,
    TOOL_GET_USER_PROFILE,
    TOOL_UPDATE_USER_PROFILE,
    TOOL_GET_CURRENT_PLAN,
    TOOL_SEARCH_KNOWLEDGE_BASE,
]

# ──────────────────────────────────────────────────────────────────────
# Tool Executor
# ──────────────────────────────────────────────────────────────────────

INJURY_MUSCLE_MAP = {
    "lower_back": ["lower back"],
    "knee": ["quadriceps"],
    "shoulder": ["shoulders"],
    "neck": ["neck"],
    "wrist": ["forearms"],
    "ankle": ["calves"],
    "hip": ["glutes", "hip flexors"],
    "elbow": ["triceps", "biceps"],
}


class ToolExecutor:
    def __init__(self, registry, inference, safety_filter, knowledge_store=None):
        self.registry = registry
        self.inference = inference
        self.safety_filter = safety_filter
        self.knowledge_store = knowledge_store
        self._user_profile: dict[str, Any] = {}
        self._current_plan: dict[str, Any] = {"weekly_schedule": [], "risk_assessment": {}}

    @property
    def current_plan(self) -> dict[str, Any]:
        return self._current_plan

    @current_plan.setter
    def current_plan(self, plan: dict[str, Any]):
        self._current_plan = plan

    @property
    def user_profile(self) -> dict[str, Any]:
        return self._user_profile

    @user_profile.setter
    def user_profile(self, profile: dict[str, Any]):
        self._user_profile = profile

    def dispatch(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Route a tool call to the correct executor and return JSON result."""
        method = getattr(self, f"_exec_{tool_name}", None)
        if method is None:
            return json.dumps({"error": f"Unknown tool: {tool_name}"})
        try:
            result = method(**arguments)
            return json.dumps(result, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": f"Tool {tool_name} failed: {e}"}, ensure_ascii=False)

    def _exec_search_exercises(self, muscle: str = "", equipment: str = "",
                               level: str = "", keyword: str = "", limit: int = 20, **kwargs) -> dict:
        results = []
        kw = (keyword or "").lower()
        m = (muscle or "").lower()
        eq = (equipment or "").lower()
        lv = (level or "").lower()
        lim = min(limit, 50)

        for ex in self.registry.exercises:
            if kw and kw not in ex["name"].lower():
                continue
            if m and m not in [mu.lower() for mu in ex.get("primaryMuscles", [])]:
                continue
            if eq and ex.get("equipment", "").lower() != eq:
                continue
            if lv and ex.get("level", "").lower() != lv:
                continue
            if len(results) >= lim:
                break
            results.append(self._summarize_exercise(ex))
        return {"count": len(results), "exercises": results}

    def _exec_check_risk(self, exercise_name: str, **kwargs) -> dict:
        ex = self.registry.find_by_name(exercise_name)
        if ex is None:
            ex = self.registry.fuzzy_find(exercise_name)
        if ex is None:
            return {"error": f"Exercise '{exercise_name}' not found in database."}
        result = self.inference.predict(self._user_profile, ex)
        return {
            "exercise": ex["name"],
            "risk": result["risk"],
            "probability": result["probability"],
            "scores": result["scores"],
        }

    def _exec_get_exercise_details(self, exercise_name: str, **kwargs) -> dict:
        ex = self.registry.find_by_name(exercise_name)
        if ex is None:
            ex = self.registry.fuzzy_find(exercise_name)
        if ex is None:
            return {"error": f"Exercise '{exercise_name}' not found."}
        return {
            "name": ex["name"],
            "primaryMuscles": ex.get("primaryMuscles", []),
            "secondaryMuscles": ex.get("secondaryMuscles", []),
            "equipment": ex.get("equipment", ""),
            "level": ex.get("level", ""),
            "force": ex.get("force", ""),
            "mechanic": ex.get("mechanic", ""),
            "category": ex.get("category", ""),
            "instructions": ex.get("instructions", []),
            "images": [f"/images/{img}" for img in ex.get("images", [])],
        }

    def _exec_generate_training_plan(self, sessions_per_week: int,
                                     weekly_schedule: list[dict],
                                     message: str = "", **kwargs) -> dict:
        # Enrich exercises with images from DB
        for sess in weekly_schedule:
            for ex in sess.get("exercises", []):
                db_ex = self.registry.find_by_name(ex["name"])
                if db_ex:
                    ex["images"] = [f"/images/{img}" for img in db_ex.get("images", [])]

        # Safety filter
        safe_plan, replaced = self.safety_filter.filter_weekly_plan(
            self._user_profile, weekly_schedule
        )

        # Build action scores
        all_exs = [ex for s in safe_plan for ex in s["exercises"]]
        action_scores = self._build_action_scores(all_exs)

        plan = {
            "weekly_schedule": safe_plan,
            "risk_assessment": {
                "overall_risk": "caution" if replaced else "safe",
                "action_scores": action_scores,
                "replaced_actions": replaced,
            },
        }
        self._current_plan = plan  # update state

        return {
            "status": "ok",
            "plan": plan,
            "message": message,
            "replacements_made": len(replaced),
        }

    def _exec_modify_plan(self, actions: list[dict], **kwargs) -> dict:
        weekly_plan = self._current_plan.get("weekly_schedule", [])

        for action in actions:
            a_type = action.get("type", "")
            target = action.get("target", "").lower()
            target_session = action.get("session", 1)

            if a_type == "remove":
                for session in weekly_plan:
                    if session.get("session") == target_session or len(weekly_plan) == 1:
                        session["exercises"] = [
                            e for e in session.get("exercises", [])
                            if e.get("name", "").lower() != target
                        ]
            elif a_type == "replace":
                for session in weekly_plan:
                    for i, e in enumerate(session.get("exercises", [])):
                        if e.get("name", "").lower() == target:
                            replacement = self._find_replacement(
                                action.get("reason", "safety"), e
                            )
                            if replacement:
                                session["exercises"][i] = {
                                    "name": replacement["name"],
                                    "sets": e.get("sets", 3),
                                    "reps": e.get("reps", "10-12"),
                                    "notes": f"[Replaced: {action.get('reason', 'safety')}]",
                                    "images": [f"/images/{img}" for img in replacement.get("images", [])],
                                }
            elif a_type == "add":
                muscle = action.get("muscle", "")
                count = min(action.get("count", 1), 5)
                candidates = self.registry.get_by_muscle(muscle)
                target_sess = next(
                    (s for s in weekly_plan if s.get("session") == target_session),
                    weekly_plan[0] if weekly_plan else None,
                )
                if target_sess is None:
                    continue
                added = 0
                for c in candidates:
                    if added >= count:
                        break
                    if not any(e.get("name", "") == c["name"] for e in target_sess["exercises"]):
                        target_sess["exercises"].append({
                            "name": c["name"],
                            "sets": 3,
                            "reps": "10-12",
                            "notes": f"[Added: {muscle}]",
                            "images": [f"/images/{img}" for img in c.get("images", [])],
                        })
                        added += 1

        # Re-run safety filter
        safe_plan, replaced = self.safety_filter.filter_weekly_plan(
            self._user_profile, weekly_plan
        )
        all_exs = [ex for s in safe_plan for ex in s["exercises"]]
        action_scores = self._build_action_scores(all_exs)

        plan = {
            "weekly_schedule": safe_plan,
            "risk_assessment": {
                "overall_risk": "caution" if replaced else "safe",
                "action_scores": action_scores,
                "replaced_actions": replaced,
            },
        }
        self._current_plan = plan

        return {"status": "ok", "plan": plan, "actions_applied": len(actions),
                "replacements_made": len(replaced)}

    def _exec_get_user_profile(self, **kwargs) -> dict:
        return {"user_profile": self._user_profile}

    def _exec_update_user_profile(self, **kwargs) -> dict:
        changed = []
        for field in ["age", "weight", "height", "goal", "experience_level",
                      "equipment", "injury_history"]:
            if field in kwargs and kwargs[field] is not None:
                self._user_profile[field] = kwargs[field]
                changed.append(field)
        return {"status": "ok", "updated_fields": changed}

    def _exec_get_current_plan(self, **kwargs) -> dict:
        return {"current_plan": self._current_plan}

    def _exec_search_knowledge_base(self, query: str, category: str = "all",
                                    top_k: int = 3, **kwargs) -> dict:
        if self.knowledge_store is None:
            return {"error": "Knowledge base not available.", "results": []}
        top_k = min(top_k, 5)
        results = self.knowledge_store.search(query, category=category, top_k=top_k)
        return {"query": query, "category": category, "total": len(results), "results": results}

    # ── helpers ──────────────────────────────────────────────────────

    def _summarize_exercise(self, ex: dict) -> dict:
        return {
            "name": ex["name"],
            "primaryMuscles": ex.get("primaryMuscles", []),
            "secondaryMuscles": ex.get("secondaryMuscles", []),
            "equipment": ex.get("equipment", ""),
            "level": ex.get("level", ""),
            "category": ex.get("category", ""),
            "force": ex.get("force", ""),
            "mechanic": ex.get("mechanic", ""),
        }

    def _build_action_scores(self, exercises: list[dict]) -> list[dict]:
        scores = []
        for ex in exercises:
            name = ex.get("name", "")
            db_ex = self.registry.find_by_name(name)
            if db_ex:
                result = self.inference.predict(self._user_profile, db_ex)
                scores.append({
                    "action": name,
                    "risk": result["risk"],
                    "probability": result["probability"],
                    "images": ex.get("images", []),
                })
        return scores

    def _find_replacement(self, reason: str, exercise: dict) -> dict | None:
        primary_muscles = exercise.get("primaryMuscles", [])
        if not primary_muscles:
            return None
        candidates = self.registry.get_by_muscle(primary_muscles[0])
        for c in candidates:
            if c.get("name", "") != exercise.get("name", ""):
                return c
        if candidates:
            return candidates[0]
        return None
