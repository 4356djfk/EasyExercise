import pytest
import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

from classifier.model.fusion import CrossAttentionFusion


class TestCrossAttentionFusion:
    @pytest.fixture
    def fusion(self):
        return CrossAttentionFusion(embed_dim=128, num_heads=4, hidden_dim=256, dropout=0.3)

    def test_output_shape(self, fusion):
        user_embed = torch.randn(8, 128)
        action_embed = torch.randn(8, 128)
        out = fusion(user_embed, action_embed)
        assert out.shape == (8, 256)

    def test_output_is_not_zero(self, fusion):
        user_embed = torch.randn(4, 128)
        action_embed = torch.randn(4, 128)
        out = fusion(user_embed, action_embed)
        assert out.abs().sum() > 0

    def test_deterministic_in_eval(self, fusion):
        fusion.eval()
        user_embed = torch.randn(2, 128)
        action_embed = torch.randn(2, 128)
        out1 = fusion(user_embed, action_embed)
        out2 = fusion(user_embed, action_embed)
        assert torch.allclose(out1, out2)
