import json
import os
from typing import Any
import torch
from torch.utils.data import Dataset

FORCE_MAP = {"push": [1, 0, 0], "pull": [0, 1, 0], "static": [0, 0, 1]}
LEVEL_MAP = {"beginner": 0, "intermediate": 1, "expert": 2}
CATEGORIES = ["powerlifting", "strength", "stretching", "cardio",
              "olympic weightlifting", "strongman", "plyometrics"]
EQUIPMENTS = ["medicine ball", "dumbbell", "body only", "bands", "kettlebells",
              "foam roll", "cable", "machine", "barbell", "exercise ball",
              "e-z curl bar", "other"]
MUSCLES = ["abdominals", "abductors", "adductors", "biceps", "calves",
           "chest", "forearms", "glutes", "hamstrings", "lats",
           "lower back", "middle back", "neck", "quadriceps", "shoulders",
           "traps", "triceps"]
INJURY_TYPES = ["lower_back", "knee", "shoulder", "neck", "wrist", "ankle", "hip", "elbow"]


def _multi_hot(items: list[str], vocabulary: list[str]) -> list[float]:
    return [1.0 if v in items else 0.0 for v in vocabulary]


def encode_user_features(user: dict[str, Any]) -> torch.Tensor:
    features = []
    features.append(user.get("age", 30) / 100.0)
    features.append(user.get("bmi", 25.0) / 50.0)
    features.append(min(user.get("experience_years", 0), 10) / 10.0)
    features.append(1.0 if user.get("cardiovascular_issue", False) else 0.0)
    features.extend(_multi_hot(user.get("injuries", []), INJURY_TYPES))
    return torch.tensor(features, dtype=torch.float32)


def encode_action_features(exercise: dict[str, Any]) -> torch.Tensor:
    features = []
    force = FORCE_MAP.get(exercise.get("force"), [0, 0, 0])
    features.extend(force)
    level = exercise.get("level")
    features.append(LEVEL_MAP.get(level, -1) / 3.0 if level else -1.0)
    mechanic = exercise.get("mechanic")
    features.append(1.0 if mechanic == "compound" else 0.0 if mechanic == "isolation" else -1.0)
    features.extend(_multi_hot([exercise.get("equipment", "")], EQUIPMENTS))
    features.extend(_multi_hot(exercise.get("primaryMuscles", []), MUSCLES))
    features.extend(_multi_hot(exercise.get("secondaryMuscles", []), MUSCLES))
    features.extend(_multi_hot([exercise.get("category", "")], CATEGORIES))
    return torch.tensor(features, dtype=torch.float32)


class ActionRiskDataset(Dataset):
    def __init__(self, samples: list[dict], data_dir: str = "data/exercises"):
        self.samples = samples
        self.data_dir = data_dir
        self._exercise_cache: dict[str, dict] = {}

    def __len__(self):
        return len(self.samples)

    def _load_exercise(self, exercise_id: str) -> dict:
        if exercise_id not in self._exercise_cache:
            path = os.path.join(self.data_dir, f"{exercise_id}.json")
            with open(path, "r", encoding="utf-8") as f:
                self._exercise_cache[exercise_id] = json.load(f)
        return self._exercise_cache[exercise_id]

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        user_features = encode_user_features(sample["user"])
        exercise = self._load_exercise(sample["exercise_id"])
        action_features = encode_action_features(exercise)
        return user_features, action_features, sample["label"]
