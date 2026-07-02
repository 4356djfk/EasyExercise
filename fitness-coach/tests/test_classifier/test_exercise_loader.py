import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from classifier.data.exercise_loader import ExerciseLoader


class TestExerciseLoader:
    @pytest.fixture
    def loader(self):
        return ExerciseLoader(data_dir="data")

    def test_load_all_exercises(self, loader):
        exercises = loader.load_all()
        assert len(exercises) > 800
        assert isinstance(exercises, list)

    def test_exercise_has_required_fields(self, loader):
        exercises = loader.load_all()
        ex = exercises[0]
        required = ["id", "name", "force", "level", "mechanic",
                    "equipment", "primaryMuscles", "secondaryMuscles",
                    "category", "instructions", "images"]
        for field in required:
            assert field in ex, f"Missing field: {field}"

    def test_get_by_primary_muscle(self, loader):
        exercises = loader.get_by_primary_muscle("chest")
        assert len(exercises) > 0
        for ex in exercises:
            assert "chest" in ex["primaryMuscles"]

    def test_get_by_equipment(self, loader):
        exercises = loader.get_by_equipment("dumbbell")
        assert len(exercises) > 0
        for ex in exercises:
            assert ex["equipment"] == "dumbbell"

    def test_build_muscle_index(self, loader):
        index = loader.build_muscle_index()
        assert "chest" in index
        assert "quadriceps" in index
        assert all(isinstance(v, list) for v in index.values())

    def test_get_replacement_candidates(self, loader):
        candidates = loader.get_replacement_candidates(
            primary_muscle="chest",
            equipment="dumbbell",
            exclude_ids=["Barbell_Bench_Press"]
        )
        assert len(candidates) > 0
        for c in candidates:
            assert "chest" in c["primaryMuscles"]
            assert c["equipment"] == "dumbbell"
            assert c["id"] != "Barbell_Bench_Press"
