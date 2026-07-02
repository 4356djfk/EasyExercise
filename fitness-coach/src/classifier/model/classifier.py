import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from classifier.model.encoder import UserEncoder, ActionEncoder
from classifier.model.fusion import CrossAttentionFusion


class RiskClassifier(nn.Module):
    def __init__(
        self,
        user_input_dim: int,
        action_input_dim: int,
        user_hidden_dims: list[int],
        action_hidden_dims: list[int],
        embed_dim: int,
        num_heads: int,
        fusion_hidden_dim: int,
        num_classes: int,
        dropout: float = 0.3
    ):
        super().__init__()
        self.user_encoder = UserEncoder(user_input_dim, user_hidden_dims, embed_dim, dropout)
        self.action_encoder = ActionEncoder(action_input_dim, action_hidden_dims, embed_dim, dropout)
        self.fusion = CrossAttentionFusion(embed_dim, num_heads, fusion_hidden_dim, dropout)
        self.classifier_head = nn.Sequential(
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim // 2, num_classes),
        )

    def forward(self, user_features: torch.Tensor, action_features: torch.Tensor) -> torch.Tensor:
        user_embed = self.user_encoder(user_features)
        action_embed = self.action_encoder(action_features)
        fused = self.fusion(user_embed, action_embed)
        return self.classifier_head(fused)


class OrdinalFocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, ordinal_lambda: float = 0.1):
        super().__init__()
        self.gamma = gamma
        self.ordinal_lambda = ordinal_lambda
        self.register_buffer("ordinal_penalty", torch.tensor([
            [0, 1, 3],
            [1, 0, 1],
            [3, 1, 0],
        ], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()

        probs = F.softmax(logits, dim=-1)
        ordinal_loss = 0.0
        for i in range(3):
            for j in range(3):
                if i != j:
                    ordinal_loss += self.ordinal_penalty[i, j] * (probs[:, i] * (labels == j).float()).sum()
        ordinal_loss = ordinal_loss / labels.size(0)

        return focal_loss + self.ordinal_lambda * ordinal_loss
