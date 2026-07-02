import pytest
import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from classifier.model.encoder import UserEncoder, ActionEncoder
from classifier.data.dataset import encode_user_features, encode_action_features


class TestUserEncoder:
    @pytest.fixture
    def encoder(self):
        return UserEncoder(input_dim=12, hidden_dims=[64, 128], output_dim=128, dropout=0.3)

    def test_output_shape(self, encoder):
        encoder.eval()
        user = {"age": 35, "bmi": 24.5, "injuries": ["lower_back"],
                "experience_years": 2, "cardiovascular_issue": False}
        features = encode_user_features(user).unsqueeze(0)
        with torch.no_grad():
            out = encoder(features)
        assert out.shape == (1, 128)

    def test_batch_output_shape(self, encoder):
        user = {"age": 35, "bmi": 24.5, "injuries": [],
                "experience_years": 0, "cardiovascular_issue": False}
        features = encode_user_features(user).unsqueeze(0).repeat(8, 1)
        out = encoder(features)
        assert out.shape == (8, 128)

    def test_batchnorm_present(self, encoder):
        has_bn = any(isinstance(m, torch.nn.BatchNorm1d) for m in encoder.modules())
        assert has_bn


class TestActionEncoder:
    @pytest.fixture
    def encoder(self):
        return ActionEncoder(input_dim=58, hidden_dims=[128, 128], output_dim=128, dropout=0.3)

    def test_output_shape(self, encoder):
        encoder.eval()
        exercise = {"force": "pull", "level": "intermediate", "mechanic": "compound",
                    "equipment": "barbell", "primaryMuscles": ["lower back"],
                    "secondaryMuscles": ["glutes", "hamstrings"], "category": "strength"}
        features = encode_action_features(exercise).unsqueeze(0)
        with torch.no_grad():
            out = encoder(features)
        assert out.shape == (1, 128)

    def test_batch_output_shape(self, encoder):
        exercise = {"force": "pull", "level": "intermediate", "mechanic": "compound",
                    "equipment": "barbell", "primaryMuscles": ["lower back"],
                    "secondaryMuscles": ["glutes", "hamstrings"], "category": "strength"}
        features = encode_action_features(exercise).unsqueeze(0).repeat(16, 1)
        out = encoder(features)
        assert out.shape == (16, 128)
