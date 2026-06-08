"""
Training loop with:
  - AdamW + cosine LR schedule
  - Gradient clipping
  - Recall@K and NDCG@K evaluation against the full item catalogue
  - WandB logging
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from model.two_tower import TwoTowerModel
from training.loss import InfoNCELoss


class Trainer:
    def __init__(
        self,
        model: TwoTowerModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        item_features: torch.Tensor,   # (n_items+1, feature_dim)
        item_freqs: torch.Tensor,      # (n_items+1,)
        device: torch.device,
        lr: float           = 1e-3,
        weight_decay: float = 1e-4,
        use_wandb: bool     = True,
    ):
        self.model        = model.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.item_features = item_features.to(device)
        self.item_freqs   = item_freqs.to(device)
        self.device       = device
        self.use_wandb    = use_wandb and WANDB_AVAILABLE

        self.loss_fn = InfoNCELoss().to(device)

        self.optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(self.loss_fn.parameters()),
            lr=lr, weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=10,
        )

    # ── single training epoch ─────────────────────────────────────────────────

    def _train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0

        for batch in tqdm(self.train_loader, desc="  train", leave=False):
            history   = batch["history"].to(self.device)      # (B, L)
            pos_ids   = batch["target"].to(self.device)        # (B,)
            neg_ids   = batch["negatives"].to(self.device)     # (B, n_neg)

            pos_feats = self.item_features[pos_ids]             # (B, F)
            neg_feats = self.item_features[neg_ids]             # (B, n_neg, F)
            freqs     = self.item_freqs[pos_ids]                # (B,)

            user_emb, pos_emb, neg_emb = self.model(
                history, pos_ids, pos_feats, neg_ids, neg_feats
            )
            loss = self.loss_fn(user_emb, pos_emb, neg_emb, freqs)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()

        self.scheduler.step()
        return total_loss / len(self.train_loader)

    # ── evaluation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _evaluate(self, ks: list[int] = [10, 50]) -> dict:
        self.model.eval()

        n_embed = self.model.item_tower.item_embedding.num_embeddings
        all_ids   = torch.arange(1, n_embed, device=self.device)          # (N,)
        all_feats = self.item_features[all_ids]                            # (N, F)
        all_embs  = self.model.encode_items(all_ids, all_feats)            # (N, D)

        recalls = {k: [] for k in ks}
        ndcgs   = {k: [] for k in ks}

        for batch in tqdm(self.val_loader, desc="  eval ", leave=False):
            history = batch["history"].to(self.device)
            targets = batch["target"].to(self.device)                     # (B,)

            user_embs = self.model.encode_users(history)                  # (B, D)
            scores    = torch.matmul(user_embs, all_embs.T)               # (B, N)

            for k in ks:
                topk_local = scores.topk(k, dim=1).indices                # (B, k) into all_ids
                topk_ids   = all_ids[topk_local]                          # (B, k) item indices

                for i, target in enumerate(targets.tolist()):
                    hit = (topk_ids[i] == target).any().item()
                    recalls[k].append(float(hit))

                    pos = (topk_ids[i] == target).nonzero(as_tuple=True)[0]
                    ndcgs[k].append(
                        float(1.0 / np.log2(pos[0].item() + 2)) if len(pos) else 0.0
                    )

        return {
            **{f"Recall@{k}": float(np.mean(recalls[k])) for k in ks},
            **{f"NDCG@{k}":   float(np.mean(ndcgs[k]))   for k in ks},
        }

    # ── main fit loop ─────────────────────────────────────────────────────────

    def fit(self, n_epochs: int = 10, eval_every: int = 1, save_path: Path = Path("model.pt")):
        best_recall = 0.0

        for epoch in range(1, n_epochs + 1):
            loss = self._train_epoch()
            print(f"Epoch {epoch:>2}/{n_epochs} | loss {loss:.4f}", end="")

            if epoch % eval_every == 0:
                metrics = self._evaluate()
                metric_str = "  " + "  ".join(f"{k} {v:.4f}" for k, v in metrics.items())
                print(metric_str, end="")

                if self.use_wandb:
                    import wandb
                    wandb.log({"train_loss": loss, "epoch": epoch, **metrics})

                if metrics["Recall@10"] > best_recall:
                    best_recall = metrics["Recall@10"]
                    torch.save(self.model.state_dict(), save_path)
                    print("  ✓ saved", end="")

            print()
