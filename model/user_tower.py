"""
User tower: SASRec-style self-attentive sequence encoder.

Takes a left-padded history of item IDs, looks them up through the shared
item embedding, adds learnable positional encodings, runs them through a
causally-masked transformer, and returns the last real token as the user
representation.

Causal masking: position i can only attend to positions ≤ i, which matches
the autoregressive nature of sequential recommendation and prevents the
model from cheating by looking at future items during training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UserTower(nn.Module):
    def __init__(
        self,
        item_embedding: nn.Embedding,  # shared with ItemTower
        max_seq_len: int,
        n_heads: int = 2,
        n_layers: int = 2,
        dropout: float = 0.1,
        output_dim: int = 128,
    ):
        super().__init__()
        embed_dim = item_embedding.embedding_dim

        self.item_embedding = item_embedding
        self.max_seq_len    = max_seq_len
        self.embed_dim      = embed_dim

        # position 0 = PAD position (gets a zero-ish embedding via masking)
        self.pos_embedding = nn.Embedding(max_seq_len + 1, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,   # pre-norm stabilises training
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.output_proj = nn.Linear(embed_dim, output_dim)
        self.dropout     = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.pos_embedding.weight, std=0.02)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """
        history : (B, L)  long, left-padded, 0 = PAD
        returns : (B, output_dim)  L2-normalized user embeddings
        """
        B, L = history.shape

        pad_mask = history == 0   # (B, L) — True where token is PAD

        # Positional indices: 1…L for real tokens, 0 for PAD slots
        pos = torch.arange(1, L + 1, device=history.device).unsqueeze(0)  # (1, L)
        pos = pos.masked_fill(pad_mask, 0)

        x = self.item_embedding(history) + self.pos_embedding(pos)   # (B, L, D)
        x = self.dropout(x)

        # Upper-triangular causal mask (additive, -inf blocks future tokens)
        causal = torch.triu(
            torch.full((L, L), float("-inf"), device=history.device), diagonal=1
        )

        x = self.transformer(x, mask=causal, src_key_padding_mask=pad_mask)

        # For left-padded sequences the last position is always the most
        # recent real token — no gather needed.
        user_repr = x[:, -1, :]                          # (B, D)
        return F.normalize(self.output_proj(user_repr), dim=-1)
