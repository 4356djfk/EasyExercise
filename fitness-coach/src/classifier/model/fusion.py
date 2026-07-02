import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, user_embed: torch.Tensor, action_embed: torch.Tensor) -> torch.Tensor:
        user_unsqueezed = user_embed.unsqueeze(1)
        action_unsqueezed = action_embed.unsqueeze(1)
        attended, _ = self.cross_attn(query=user_unsqueezed, key=action_unsqueezed, value=action_unsqueezed)
        attended = self.norm(attended + user_unsqueezed)
        concat = torch.cat([attended.squeeze(1), action_embed], dim=-1)
        return self.mlp(concat)
