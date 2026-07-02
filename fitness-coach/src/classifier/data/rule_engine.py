from enum import IntEnum
from typing import Any


class RiskLabel(IntEnum):
    SAFE = 0
    CAUTION = 1
    HIGH = 2


class RuleEngine:
    HIGH_RISK_PAIRS = [
        {"injury": "lower_back", "primary_muscle": "lower back", "mechanic": "compound"},
        {"injury": "knee", "primary_muscle": "quadriceps", "mechanic": "compound"},
        {"injury": "shoulder", "primary_muscle": "shoulders", "mechanic": None},
        {"injury": "neck", "primary_muscle": "neck", "mechanic": None},
    ]

    CAUTION_RULES = [
        lambda u, a: u["bmi"] > 30 and a.get("category") in ("plyometrics", "cardio"),
        lambda u, a: u["cardiovascular_issue"] and a.get("category") == "cardio",
        lambda u, a: u["experience_years"] < 1 and a.get("level") == "expert",
    ]

    def evaluate(self, user: dict[str, Any], exercise: dict[str, Any]) -> RiskLabel:
        for pair in self.HIGH_RISK_PAIRS:
            if pair["injury"] in user.get("injuries", []):
                muscles = exercise.get("primaryMuscles", [])
                if pair["primary_muscle"] in muscles:
                    if pair["mechanic"] is None or exercise.get("mechanic") == pair["mechanic"]:
                        return RiskLabel.HIGH

        for rule in self.CAUTION_RULES:
            if rule(user, exercise):
                return RiskLabel.CAUTION

        return RiskLabel.SAFE

    def generate_dataset(
        self, users: list[dict[str, Any]], exercises: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        samples = []
        for user in users:
            for ex in exercises:
                label = self.evaluate(user, ex)
                samples.append({"user": user, "exercise_id": ex["id"], "label": int(label)})
        return samples
