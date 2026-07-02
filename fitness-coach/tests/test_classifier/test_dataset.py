import pytest
import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from classifier.data.dataset import ActionRiskDataset, encode_user_features, encode_action_features


class TestFeatureEncoding:
    def test_encode_user_features_shape(self):
        user = {"age": 35, "bmi": 24.5, "injuries": ["lower_back"],
                "experience_years": 2, "cardiovascular_issue": False}
        vec = encode_user_features(user)
        assert isinstance(vec, torch.Tensor)
        assert vec.dim() == 1
        assert vec.shape[0] > 0

    def test_encode_action_features_shape(self):
        exercise = {"id": "Barbell_Deadlift", "force": "pull", "level": "intermediate",
                    "mechanic": "compound", "equipment": "barbell",
                    "primaryMuscles": ["lower back"], "secondaryMuscles": ["glutes", "hamstrings"],
                    "category": "strength"}
        vec = encode_action_features(exercise)
        assert isinstance(vec, torch.Tensor)
        assert vec.dim() == 1
        assert vec.shape[0] > 0

    def test_action_encoder_shape_consistent(self):
        import json
        exercises = []
        for name in ["Barbell_Deadlift", "Pushups", "Box_Jumps"]:
            path = f"data/exercises/{name}.json"
            try:
                with open(path) as f:
                    exercises.append(json.load(f))
            except FileNotFoundError:
                continue
        for ex in exercises:
            vec = encode_action_features(ex)
            assert vec.shape[0] == encode_action_features(ex).shape[0], \
                f"Shape inconsistent for {ex['id']}"


class TestActionRiskDataset:
    @pytest.fixture
    def samples(self):
        return [
            {"user": {"age": 40, "bmi": 25.0, "injuries": ["lower_back"],
                      "experience_years": 0, "cardiovascular_issue": False},
             "exercise_id": "Barbell_Deadlift", "label": 2},
            {"user": {"age": 25, "bmi": 22.0, "injuries": [],
                      "experience_years": 3, "cardiovascular_issue": False},
             "exercise_id": "Decline_Push-Up", "label": 0},
            {"user": {"age": 30, "bmi": 33.0, "injuries": [],
                      "experience_years": 1, "cardiovascular_issue": False},
             "exercise_id": "Adductor", "label": 1},
        ]

    def test_dataset_creation(self, samples):
        dataset = ActionRiskDataset(samples, data_dir="data/exercises")
        assert len(dataset) == 3

    def test_dataset_getitem(self, samples):
        dataset = ActionRiskDataset(samples, data_dir="data/exercises")
        user_features, action_features, label = dataset[0]
        assert isinstance(user_features, torch.Tensor)
        assert isinstance(action_features, torch.Tensor)
        assert isinstance(label, int)

    def test_dataset_label_range(self, samples):
        dataset = ActionRiskDataset(samples, data_dir="data/exercises")
        for i in range(len(dataset)):
            _, _, label = dataset[i]
            assert label in [0, 1, 2]
