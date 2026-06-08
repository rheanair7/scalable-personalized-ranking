"""
InfoNCE loss with two enhancements:

1. In-batch negatives — every positive item in the batch acts as a negative
   for every other user in the batch.  This is free: no extra forward passes.

2. Sampling-bias correction (Yi et al., RecSys 2019) — in-batch negatives
   over-represent popular items because popular items appear as positives more
   often.  Subtracting log(p_i) from the logit for item i corrects for this
   and gives an unbiased gradient.

3. Learnable temperature — initialised to 0.07 and optimised jointly with
   the model so it can adapt to the embedding geometry.

Hard negatives (from the DataLoader) are appended to the logit matrix so
they contribute additional gradient signal without requiring a separate loss.

Reference: Yi et al., "Sampling-Bias-Corrected Neural Modeling for Large
Corpus Item Recommendations", Google, RecSys 2019.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    def __init__(self, init_temperature: float = 0.07, use_freq_correction: bool = True):
        super().__init__()
        self.log_temperature    = nn.Parameter(torch.tensor(init_temperature).log())
        self.use_freq_correction = use_freq_correction

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(min=1e-4)

    def forward(
        self,
        user_emb: torch.Tensor,                    # (B, D)  L2-normalised
        pos_emb: torch.Tensor,                     # (B, D)  L2-normalised
        neg_emb: torch.Tensor | None = None,       # (B, n_neg, D)
        item_freqs: torch.Tensor | None = None,    # (B,)  sampling probability
    ) -> torch.Tensor:
        B = user_emb.size(0)

        # In-batch similarity matrix (B, B): logits[i,j] = sim(user_i, item_j)
        # Diagonal entries are the positive pairs.
        logits = torch.matmul(user_emb, pos_emb.T) / self.temperature   # (B, B)

        if self.use_freq_correction and item_freqs is not None:
            # Subtract log(p_j) from column j to remove popularity bias
            correction = torch.log(item_freqs.clamp(min=1e-9)).unsqueeze(0)  # (1, B)
            logits = logits - correction

        if neg_emb is not None:
            # (B, n_neg): similarity of each user to its hard negatives
            hard_logits = torch.bmm(
                user_emb.unsqueeze(1),           # (B, 1, D)
                neg_emb.transpose(1, 2),         # (B, D, n_neg)
            ).squeeze(1) / self.temperature      # (B, n_neg)
            logits = torch.cat([logits, hard_logits], dim=1)   # (B, B + n_neg)

        # Label for sample i is column i (its own positive)
        labels = torch.arange(B, device=user_emb.device)
        return F.cross_entropy(logits, labels)
