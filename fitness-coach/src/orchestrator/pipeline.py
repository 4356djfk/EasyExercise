from typing import Any
from llm.deepseek_client import DeepSeekClient
from classifier.inference import RiskInference
from .action_registry import ActionRegistry
from .safety_filter import SafetyFilter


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


class Orchestrator:
    def __init__(self, registry: ActionRegistry, inference: RiskInference,
                 llm_client: DeepSeekClient, risk_threshold: float = 0.5):
        self.registry = registry
        self.inference = inference
        self.llm_client = llm_client
        self.safety_filter = SafetyFilter(registry, inference, risk_threshold)

    def generate_plan(self, user: dict[str, Any], preferences: dict[str, Any]) -> dict[str, Any]:
        candidates = self._get_candidates(user)
        result = self.llm_client.generate_plan(user, preferences, candidates)
        message = result.get("message", "")
        weekly_plan = result.get("weekly_plan", [])
        safe_weekly_plan, replaced = self.safety_filter.filter_weekly_plan(user, weekly_plan)
        all_exs = [ex for s in safe_weekly_plan for ex in s["exercises"]]
        return {
            "plan": {
                "weekly_schedule": safe_weekly_plan,
                "risk_assessment": {
                    "overall_risk": self._overall_risk(all_exs, replaced),
                    "action_scores": self._build_action_scores(user, all_exs),
                    "replaced_actions": replaced,
                }
            },
            "message": message,
        }

    def _get_candidates(self, user: dict[str, Any]) -> list[dict]:
        equipment = set(user.get("equipment", []))
        equipment.add("body only")
        level = user.get("experience_level", "beginner")
        injuries = set(user.get("injury_history", []))

        excluded_muscles = set()
        for injury in injuries:
            excluded_muscles.update(INJURY_MUSCLE_MAP.get(injury, []))

        candidates = []
        for ex in self.registry.exercises:
            ex_equipment = ex.get("equipment", "")
            if ex_equipment not in equipment:
                continue
            ex_level = ex.get("level", "")
            if level == "beginner" and ex_level not in ("beginner", ""):
                continue
            ex_muscles = set(ex.get("primaryMuscles", []))
            if ex_muscles & excluded_muscles:
                continue
            if not ex.get("images"):
                continue
            candidates.append({
                "name": ex["name"],
                "primaryMuscles": ex.get("primaryMuscles", []),
                "equipment": ex_equipment,
                "level": ex_level,
            })

        return candidates

    def _overall_risk(self, safe_exercises: list[dict], replaced: list[dict]) -> str:
        if len(replaced) == 0:
            return "safe"
        if len(safe_exercises) == 0:
            return "high"
        return "caution"

    def _build_action_scores(self, user: dict, exercises: list[dict]) -> list[dict]:
        scores = []
        for ex in exercises:
            db_ex = self.registry.find_by_name(ex.get("name", ""))
            if db_ex:
                result = self.inference.predict(user, db_ex)
                scores.append({
                    "action": ex["name"],
                    "risk": result["risk"],
                    "probability": result["probability"],
                    "images": [f"/images/{img}" for img in db_ex.get("images", [])],
                })
        return scores

    def _find_replacement_for_exercise(self, reason: str, exercise: dict) -> dict | None:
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

    def _apply_actions(self, current_plan: dict, actions: list[dict]) -> list[dict]:
        weekly_plan = current_plan.get("weekly_schedule", [])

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
                            replacement = self._find_replacement_for_exercise(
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

        return weekly_plan

    def adjust_plan(self, user: dict[str, Any] | None, current_plan: dict, messages: list[dict]) -> dict[str, Any]:
        if user is None:
            user = {}
        parsed = self.llm_client.chat(messages, current_plan, user)
        reply = parsed.get("reply", "Plan updated.")
        actions = parsed.get("actions", [])

        raw_weekly_plan = self._apply_actions(current_plan, actions)
        safe_weekly_plan, replaced = self.safety_filter.filter_weekly_plan(user, raw_weekly_plan)

        all_exs = [ex for s in safe_weekly_plan for ex in s["exercises"]]
        new_plan = {
            "weekly_schedule": safe_weekly_plan,
            "risk_assessment": {
                "overall_risk": self._overall_risk(all_exs, replaced),
                "action_scores": self._build_action_scores(user, all_exs),
                "replaced_actions": replaced,
            }
        }
        modified = len(actions) > 0 or len(replaced) > 0
        return {"message": reply, "plan": new_plan, "modified": modified}
