"""
Item tower: combines an ID embedding with content features (year + genres)
through a small MLP and L2-normalizes the output.

The ID embedding is shared with the user tower so the same latent space
is used whether an item appears as a candidate or inside a user's history.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ItemTower(nn.Module):
    def __init__(
        self,
        n_items: int,
        embed_dim: int,
        feature_dim: int,
        hidden_dim: int = 256,
        output_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()

        # index 0 = PAD (padding_idx keeps its gradient zero)
        self.item_embedding = nn.Embedding(n_items + 1, embed_dim, padding_idx=0)

        self.feature_proj = nn.Linear(feature_dim, embed_dim)

        self.mlp = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.item_embedding.weight, std=0.02)
        nn.init.xavier_uniform_(self.feature_proj.weight)
        nn.init.zeros_(self.feature_proj.bias)

    def forward(
        self,
        item_ids: torch.Tensor,      # (*)  long
        item_features: torch.Tensor, # (*, feature_dim)  float
    ) -> torch.Tensor:               # (*, output_dim)  L2-normalized
        id_emb   = self.item_embedding(item_ids)   # (*, embed_dim)
        feat_emb = self.feature_proj(item_features) # (*, embed_dim)
        x = torch.cat([id_emb, feat_emb], dim=-1)  # (*, embed_dim*2)
        return F.normalize(self.mlp(x), dim=-1)
