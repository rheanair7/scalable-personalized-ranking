"""
Two-tower model: wires the user and item towers together and shares the
item embedding between them so both towers live in the same latent space.
"""

import torch
import torch.nn as nn

from model.item_tower import ItemTower
from model.user_tower import UserTower


class TwoTowerModel(nn.Module):
    def __init__(
        self,
        n_items: int,
        feature_dim: int,
        embed_dim: int   = 64,
        hidden_dim: int  = 256,
        output_dim: int  = 128,
        max_seq_len: int = 50,
        n_heads: int     = 2,
        n_layers: int    = 2,
        dropout: float   = 0.1,
    ):
        super().__init__()

        self.item_tower = ItemTower(
            n_items=n_items,
            embed_dim=embed_dim,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            dropout=dropout,
        )

        self.user_tower = UserTower(
            item_embedding=self.item_tower.item_embedding,  # shared
            max_seq_len=max_seq_len,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            output_dim=output_dim,
        )

        self.output_dim = output_dim

    # ── convenience encoders (used during evaluation and serving) ─────────────

    def encode_users(self, history: torch.Tensor) -> torch.Tensor:
        return self.user_tower(history)

    def encode_items(
        self,
        item_ids: torch.Tensor,
        item_features: torch.Tensor,
    ) -> torch.Tensor:
        return self.item_tower(item_ids, item_features)

    # ── training forward ──────────────────────────────────────────────────────

    def forward(
        self,
        history: torch.Tensor,        # (B, L)
        pos_ids: torch.Tensor,         # (B,)
        pos_feats: torch.Tensor,       # (B, feature_dim)
        neg_ids: torch.Tensor,         # (B, n_neg)
        neg_feats: torch.Tensor,       # (B, n_neg, feature_dim)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, n_neg = neg_ids.shape

        user_emb = self.encode_users(history)                        # (B, D)
        pos_emb  = self.encode_items(pos_ids, pos_feats)             # (B, D)

        # Flatten negatives, encode, reshape back
        neg_emb = self.encode_items(
            neg_ids.view(B * n_neg),
            neg_feats.view(B * n_neg, -1),
        ).view(B, n_neg, -1)                                         # (B, n_neg, D)

        return user_emb, pos_emb, neg_emb
