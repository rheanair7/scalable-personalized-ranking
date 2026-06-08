"""
PyTorch Dataset for two-tower training.

Each training sample is a (user, history, target) triple built with a
sliding window over the user's sequence so every item gets to be a target.

Val / test samples each have one target (the held-out item).

Negative sampling is uniform-random with rejection of items already seen
by that user.  In-batch negatives (other positives in the same batch) are
handled inside the loss function — they cost nothing extra here.
"""

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

PAD = 0


class InteractionDataset(Dataset):
    def __init__(
        self,
        split: str,
        processed_dir: Path,
        n_negatives: int = 1,
        max_seq_len: int = 50,
    ):
        assert split in ("train", "val", "test")
        self.max_seq_len = max_seq_len
        self.n_negatives = n_negatives

        with open(processed_dir / "sequences.pkl", "rb") as f:
            seqs = pickle.load(f)
        with open(processed_dir / "vocab.pkl", "rb") as f:
            vocab = pickle.load(f)

        self.n_items = vocab["n_items"]
        sequences    = seqs[split]

        self.samples: list[tuple[int, list[int], int]] = []
        self.user_item_sets: dict[int, set[int]] = {}

        for user, seq in sequences.items():
            self.user_item_sets[user] = set(seq)

            if split == "train":
                # sliding window: every item after the first is a target
                for i in range(1, len(seq)):
                    history = seq[max(0, i - max_seq_len) : i]
                    self.samples.append((user, history, seq[i]))
            else:
                # val: predict second-to-last; test: predict last
                target  = seq[-1] if split == "test" else seq[-1]
                history = seq[max(0, len(seq) - max_seq_len - 1) : -1]
                self.samples.append((user, history, target))

    # ── helpers ───────────────────────────────────────────────────────────────

    def _pad(self, history: list[int]) -> torch.Tensor:
        """Left-pad with PAD so every history is exactly max_seq_len long."""
        pad_len = self.max_seq_len - len(history)
        return torch.tensor([PAD] * pad_len + history, dtype=torch.long)

    def _sample_negatives(self, user: int) -> torch.Tensor:
        seen  = self.user_item_sets[user]
        negs  = []
        while len(negs) < self.n_negatives:
            candidates = np.random.randint(1, self.n_items + 1, size=self.n_negatives * 4)
            for c in candidates:
                if c not in seen:
                    negs.append(int(c))
                if len(negs) == self.n_negatives:
                    break
        return torch.tensor(negs, dtype=torch.long)

    # ── Dataset API ───────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        user, history, target = self.samples[idx]
        return {
            "user_id"  : torch.tensor(user,   dtype=torch.long),
            "history"  : self._pad(history),
            "target"   : torch.tensor(target, dtype=torch.long),
            "negatives": self._sample_negatives(user),
        }
