from typing import Any
from classifier.inference import RiskInference
from .action_registry import ActionRegistry


class SafetyFilter:
    def __init__(self, registry: ActionRegistry, inference: RiskInference, threshold: float = 0.5):
        self.registry = registry
        self.inference = inference
        self.threshold = threshold

    def filter(self, user: dict[str, Any] | None, exercises: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
        if user is None:
            user = {}
        kept = []
        replaced = []
        for ex in exercises:
            db_exercise = self.registry.find_by_name(ex.get("name", ""))
            if db_exercise is None:
                # try fuzzy match just for images
                db_exercise = self.registry.fuzzy_find(ex.get("name", ""))
            if db_exercise is None:
                kept.append(ex)
                continue
            result = self.inference.predict(user, db_exercise)
            if result["risk"] == "high" and result["probability"] > self.threshold:
                replacement = self._find_replacement(user, db_exercise)
                replaced.append({
                    "original": ex.get("name"),
                    "original_id": db_exercise["id"],
                    "risk_level": "high",
                    "probability": result["probability"],
                    "replacement": replacement.get("name") if replacement else None,
                    "reason": self._get_risk_reason(user, db_exercise),
                })
                if replacement:
                    repl_ex = {
                        "name": replacement["name"],
                        "sets": ex.get("sets", 3),
                        "reps": ex.get("reps", "10-12"),
                        "notes": f"[SAFE REPLACEMENT] {ex.get('notes', '')}",
                        "images": [f"/images/{img}" for img in replacement.get("images", [])],
                    }
                    kept.append(repl_ex)
            else:
                ex["images"] = [f"/images/{img}" for img in db_exercise.get("images", [])]
                kept.append(ex)
        return kept, replaced

    def filter_weekly_plan(self, user: dict[str, Any] | None, weekly_plan: list[dict]) -> tuple[list[dict], list[dict]]:
        """Filter exercises across all sessions. Returns (safe_weekly_plan, all_replaced)."""
        all_replaced = []
        safe_plan = []
        for session in weekly_plan:
            safe_exs, replaced = self.filter(user, session.get("exercises", []))
            safe_plan.append({
                "session": session.get("session"),
                "focus": session.get("focus", ""),
                "exercises": safe_exs,
            })
            all_replaced.extend(replaced)
        return safe_plan, all_replaced

    def _find_replacement(self, user: dict[str, Any] | None, exercise: dict[str, Any]) -> dict | None:
        if user is None:
            user = {}
        primary = exercise.get("primaryMuscles", [])
        equipment = exercise.get("equipment", "")
        for muscle in primary:
            candidates = self.registry.get_by_muscle(muscle)
            best_score = float("inf")
            best = None
            for c in candidates:
                if c["id"] == exercise["id"]:
                    continue
                if equipment and c.get("equipment") != equipment:
                    continue
                result = self.inference.predict(user, c)
                high_prob = result["scores"].get("high", 1.0)
                if high_prob < best_score:
                    best_score = high_prob
                    best = c
            if best and best_score < self.threshold:
                return best
        return None

    def _get_risk_reason(self, user: dict[str, Any] | None, exercise: dict[str, Any]) -> str:
        if user is None:
            user = {}
        reasons = []
        injuries = set(user.get("injury_history", []))
        primary = set(exercise.get("primaryMuscles", []))
        if "lower_back" in str(injuries).lower() and "lower back" in primary:
            reasons.append("lower back stress")
        if "knee" in str(injuries).lower() and "quadriceps" in primary:
            reasons.append("knee joint load")
        return ", ".join(reasons) if reasons else "identified risk pattern"
