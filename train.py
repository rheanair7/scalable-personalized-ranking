"""
Entry point.  Run this to preprocess data (once) then train the model.

Usage:
    python train.py                     # full run with WandB
    python train.py --no-wandb          # skip WandB logging
    python train.py --epochs 3          # quick smoke test
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.preprocess import preprocess
from data.dataset import InteractionDataset
from model.two_tower import TwoTowerModel
from training.trainer import Trainer

PROCESSED_DIR = Path("data/processed")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CFG = {
    "embed_dim"   : 64,
    "hidden_dim"  : 256,
    "output_dim"  : 128,
    "max_seq_len" : 50,
    "n_heads"     : 2,
    "n_layers"    : 2,
    "dropout"     : 0.1,
    "batch_size"  : 1024,
    "lr"          : 1e-3,
    "weight_decay": 1e-4,
    "n_epochs"    : 10,
    "n_negatives" : 1,
}


def main(use_wandb: bool = True, n_epochs: int = CFG["n_epochs"]):
    # ── preprocess once ───────────────────────────────────────────────────────
    if not (PROCESSED_DIR / "vocab.pkl").exists():
        preprocess()

    with open(PROCESSED_DIR / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)

    n_items     = vocab["n_items"]
    feature_dim = vocab["feature_dim"]

    # ── datasets ──────────────────────────────────────────────────────────────
    train_ds = InteractionDataset(
        "train", PROCESSED_DIR,
        n_negatives=CFG["n_negatives"],
        max_seq_len=CFG["max_seq_len"],
    )
    val_ds = InteractionDataset(
        "val", PROCESSED_DIR,
        n_negatives=0,
        max_seq_len=CFG["max_seq_len"],
    )

    train_loader = DataLoader(
        train_ds, batch_size=CFG["batch_size"],
        shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=512,
        shuffle=False, num_workers=2, pin_memory=True,
    )

    # ── item features + sampling frequencies ──────────────────────────────────
    item_features = torch.tensor(
        np.load(PROCESSED_DIR / "item_features.npy"), dtype=torch.float32
    )
    item_freqs = torch.tensor(
        np.load(PROCESSED_DIR / "item_freqs.npy"), dtype=torch.float32
    )

    # ── model ─────────────────────────────────────────────────────────────────
    model = TwoTowerModel(
        n_items=n_items, feature_dim=feature_dim,
        **{k: CFG[k] for k in
           ["embed_dim","hidden_dim","output_dim","max_seq_len",
            "n_heads","n_layers","dropout"]},
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params : {total_params:,}")
    print(f"Device       : {DEVICE}")
    print(f"Train samples: {len(train_ds):,}")
    print(f"Val samples  : {len(val_ds):,}")

    # ── WandB ─────────────────────────────────────────────────────────────────
    if use_wandb:
        try:
            import wandb
            wandb.init(project="scalable-personalized-ranking", config=CFG)
        except Exception as e:
            print(f"WandB init failed ({e}), continuing without logging.")
            use_wandb = False

    # ── train ─────────────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        item_features=item_features,
        item_freqs=item_freqs,
        device=DEVICE,
        lr=CFG["lr"],
        weight_decay=CFG["weight_decay"],
        use_wandb=use_wandb,
    )
    trainer.fit(n_epochs=n_epochs, eval_every=1)
    print("Training complete. Best checkpoint saved to model.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--epochs",   type=int, default=CFG["n_epochs"])
    args = parser.parse_args()
    main(use_wandb=not args.no_wandb, n_epochs=args.epochs)
