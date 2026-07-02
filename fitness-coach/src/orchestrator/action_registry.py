from typing import Optional
from classifier.data.exercise_loader import ExerciseLoader


class ActionRegistry:
    def __init__(self, data_dir: str = "data"):
        self.loader = ExerciseLoader(data_dir)
        self.exercises: list[dict] = self.loader.load_all()
        self._by_id: dict[str, dict] = {ex["id"].lower(): ex for ex in self.exercises}
        self._by_muscle: dict[str, list[dict]] = self.loader.build_muscle_index()

    def get_by_id(self, exercise_id: str) -> Optional[dict]:
        return self._by_id.get(exercise_id)

    def find_by_name(self, name: str) -> Optional[dict]:
        def normalize(s: str) -> str:
            return s.lower().replace(" ", "_").replace("-", "_").replace("'", "").replace(".", "")
        norm = normalize(name)
        # try exact ID match
        ex = self._by_id.get(norm)
        if ex:
            return ex
        # try without trailing 's' (plural → singular)
        if norm.endswith("s"):
            ex = self._by_id.get(norm[:-1])
            if ex:
                return ex
        # try with 's' added (singular → plural)
        ex = self._by_id.get(norm + "s")
        if ex:
            return ex
        # remove all non-alphanumeric chars and compare character sequence
        seq = "".join(c for c in norm if c.isalnum())
        for ex in self.exercises:
            db_seq = "".join(c for c in normalize(ex["name"]) if c.isalnum())
            if db_seq == seq or db_seq == seq + "s":
                return ex
        return None

    def fuzzy_find(self, name: str) -> Optional[dict]:
        def stem(word: str) -> str:
            w = word.rstrip("s")
            return w if len(w) >= 3 else word
        words = [stem(w) for w in name.lower().replace("-", " ").replace("_", " ").split()]
        # try to find an exercise containing all the search words (after stemming)
        for ex in self.exercises:
            db_name = ex["name"].lower().replace("-", " ").replace("_", " ")
            db_words = [stem(w) for w in db_name.split()]
            if all(any(w in dw for dw in db_words) for w in words):
                return ex
        return None

    def get_by_muscle(self, muscle: str) -> list[dict]:
        return self._by_muscle.get(muscle, [])
