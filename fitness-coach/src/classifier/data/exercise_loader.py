import json
import os
from typing import Optional


class ExerciseLoader:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self._exercises: Optional[list[dict]] = None
        self._muscle_index: Optional[dict[str, list[dict]]] = None

    def load_all(self) -> list[dict]:
        if self._exercises is None:
            path = os.path.join(self.data_dir, "exercises.json")
            with open(path, "r", encoding="utf-8") as f:
                self._exercises = json.load(f)
        return self._exercises

    def get_by_primary_muscle(self, muscle: str) -> list[dict]:
        return [ex for ex in self.load_all()
                if muscle in ex.get("primaryMuscles", [])]

    def get_by_equipment(self, equipment: str) -> list[dict]:
        return [ex for ex in self.load_all()
                if ex.get("equipment") == equipment]

    def build_muscle_index(self) -> dict[str, list[dict]]:
        if self._muscle_index is None:
            self._muscle_index = {}
            for ex in self.load_all():
                for muscle in ex.get("primaryMuscles", []):
                    self._muscle_index.setdefault(muscle, []).append(ex)
        return self._muscle_index

    def get_replacement_candidates(
        self,
        primary_muscle: str,
        equipment: Optional[str] = None,
        exclude_ids: Optional[list[str]] = None
    ) -> list[dict]:
        exclude = set(exclude_ids or [])
        index = self.build_muscle_index()
        candidates = [
            ex for ex in index.get(primary_muscle, [])
            if ex["id"] not in exclude
        ]
        if equipment:
            candidates = [
                ex for ex in candidates
                if ex.get("equipment") == equipment
            ]
        return candidates
