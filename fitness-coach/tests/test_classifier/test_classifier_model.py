import pytest
import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from classifier.model.classifier import RiskClassifier, OrdinalFocalLoss
from classifier.data.dataset import encode_user_features, encode_action_features


class TestRiskClassifier:
    @pytest.fixture
    def model(self):
        return RiskClassifier(
            user_input_dim=12, action_input_dim=58,
            user_hidden_dims=[64, 128], action_hidden_dims=[128, 128],
            embed_dim=128, num_heads=4, fusion_hidden_dim=256,
            num_classes=3, dropout=0.3
        )

    def test_output_shape(self, model):
        model.eval()
        user = {"age": 35, "bmi": 24.5, "injuries": [],
                "experience_years": 2, "cardiovascular_issue": False}
        exercise = {"force": "pull", "level": "intermediate", "mechanic": "compound",
                    "equipment": "barbell", "primaryMuscles": ["lower back"],
                    "secondaryMuscles": ["glutes", "hamstrings"], "category": "strength"}
        uf = encode_user_features(user).unsqueeze(0)
        af = encode_action_features(exercise).unsqueeze(0)
        with torch.no_grad():
            logits = model(uf, af)
        assert logits.shape == (1, 3)

    def test_batch_output_shape(self, model):
        uf = encode_user_features({"age": 30, "bmi": 22, "injuries": [],
                                   "experience_years": 1, "cardiovascular_issue": False})
        af = encode_action_features({"force": "push", "level": "beginner", "mechanic": "isolation",
                                     "equipment": "dumbbell", "primaryMuscles": ["chest"],
                                     "secondaryMuscles": ["triceps"], "category": "strength"})
        uf_batch = uf.unsqueeze(0).repeat(16, 1)
        af_batch = af.unsqueeze(0).repeat(16, 1)
        logits = model(uf_batch, af_batch)
        assert logits.shape == (16, 3)

    def test_softmax_output_sums_to_one(self, model):
        model.eval()
        uf = encode_user_features({"age": 29, "bmi": 21, "injuries": [],
                                   "experience_years": 3, "cardiovascular_issue": False})
        af = encode_action_features({"force": "static", "level": "beginner", "mechanic": "isolation",
                                     "equipment": "body only", "primaryMuscles": ["abdominals"],
                                     "secondaryMuscles": [], "category": "stretching"})
        with torch.no_grad():
            logits = model(uf.unsqueeze(0), af.unsqueeze(0))
        probs = torch.softmax(logits, dim=-1)
        assert torch.allclose(probs.sum(dim=-1), torch.tensor(1.0))


class TestOrdinalFocalLoss:
    @pytest.fixture
    def loss_fn(self):
        return OrdinalFocalLoss(gamma=2.0, ordinal_lambda=0.1)

    def test_same_label_zero_ordinal(self, loss_fn):
        logits = torch.tensor([[10.0, 0.0, 0.0]])
        labels = torch.tensor([0])
        loss = loss_fn(logits, labels)
        assert not torch.isnan(loss)

    def test_wrong_label_high_loss(self, loss_fn):
        logits_correct = torch.tensor([[10.0, 0.0, 0.0]])
        labels = torch.tensor([0])
        loss_correct = loss_fn(logits_correct, labels)
        logits_wrong = torch.tensor([[0.0, 10.0, 0.0]])
        labels_0 = torch.tensor([0])
        loss_wrong = loss_fn(logits_wrong, labels_0)
        assert loss_wrong > loss_correct, \
            f"wrong loss {loss_wrong.item():.4f} should exceed correct loss {loss_correct.item():.4f}"

    def test_batch_loss(self, loss_fn):
        logits = torch.randn(8, 3)
        labels = torch.randint(0, 3, (8,))
        loss = loss_fn(logits, labels)
        assert loss.item() > 0
        assert loss.dim() == 0
