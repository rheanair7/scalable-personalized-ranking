"""
Downloads MovieLens-25M and builds everything the training loop needs:
  - Per-user interaction sequences sorted by timestamp
  - Item content features (year + genre multi-hot)
  - Temporal leave-one-out train / val / test split

Item indices are 1-based so that 0 can be reserved as the padding token.
"""

import os
import pickle
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ML25M_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

MIN_INTERACTIONS = 5   # drop users and items below this threshold
MAX_SEQ_LEN = 50


# ── helpers ───────────────────────────────────────────────────────────────────

def _download(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    ml_dir = raw_dir / "ml-25m"
    if ml_dir.exists():
        print("MovieLens-25M already downloaded.")
        return ml_dir

    zip_path = raw_dir / "ml-25m.zip"
    print("Downloading MovieLens-25M (~250 MB)…")
    urllib.request.urlretrieve(ML25M_URL, zip_path)
    print("Extracting…")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw_dir)
    zip_path.unlink()
    return ml_dir


def _extract_year(title: str) -> int:
    try:
        return int(title.strip()[-5:-1])
    except (ValueError, IndexError):
        return 2000


def _parse_genres(s: str) -> list[str]:
    return [] if s == "(no genres listed)" else s.split("|")


# ── main ──────────────────────────────────────────────────────────────────────

def preprocess(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ml_dir = _download(raw_dir)

    # ── load ──────────────────────────────────────────────────────────────────
    print("Loading ratings…")
    ratings = pd.read_csv(
        ml_dir / "ratings.csv",
        dtype={"userId": "int32", "movieId": "int32",
               "rating": "float32", "timestamp": "int64"},
    )

    print("Loading movies…")
    movies = pd.read_csv(ml_dir / "movies.csv")
    movies["genres_list"] = movies["genres"].apply(_parse_genres)
    movies["year"] = movies["title"].apply(_extract_year)

    # ── filter cold users / items ─────────────────────────────────────────────
    print("Filtering…")
    item_counts = ratings["movieId"].value_counts()
    ratings = ratings[ratings["movieId"].isin(item_counts[item_counts >= MIN_INTERACTIONS].index)]

    user_counts = ratings["userId"].value_counts()
    ratings = ratings[ratings["userId"].isin(user_counts[user_counts >= MIN_INTERACTIONS].index)]

    # ── 1-based item index (0 = PAD) ──────────────────────────────────────────
    item_ids = sorted(ratings["movieId"].unique())
    user_ids = sorted(ratings["userId"].unique())
    item2idx = {m: i + 1 for i, m in enumerate(item_ids)}   # 1-based
    user2idx = {u: i     for i, u in enumerate(user_ids)}   # 0-based

    ratings["item_idx"] = ratings["movieId"].map(item2idx).astype("int32")
    ratings["user_idx"] = ratings["userId"].map(user2idx).astype("int32")

    n_items = len(item_ids)
    n_users = len(user_ids)

    # ── item content features: [year_norm, genre_0, …, genre_G] ──────────────
    all_genres = sorted({g for genres in movies["genres_list"] for g in genres})
    genre2idx  = {g: i for i, g in enumerate(all_genres)}
    n_genres   = len(all_genres)
    feature_dim = 1 + n_genres

    movies_valid = movies[movies["movieId"].isin(item_ids)].copy()
    movies_valid["item_idx"] = movies_valid["movieId"].map(item2idx)

    year_min = movies_valid["year"].min()
    year_max = movies_valid["year"].max()

    # index 0 = PAD (all zeros), indices 1…n_items = real items
    item_features = np.zeros((n_items + 1, feature_dim), dtype=np.float32)
    for _, row in movies_valid.iterrows():
        idx = int(row["item_idx"])
        item_features[idx, 0] = (row["year"] - year_min) / max(year_max - year_min, 1)
        for g in row["genres_list"]:
            if g in genre2idx:
                item_features[idx, 1 + genre2idx[g]] = 1.0

    # ── build per-user sequences (sorted by timestamp) ────────────────────────
    print("Building sequences…")
    ratings_sorted = ratings.sort_values(["user_idx", "timestamp"])
    user_sequences = (
        ratings_sorted.groupby("user_idx")["item_idx"]
        .apply(list)
        .to_dict()
    )

    # ── leave-one-out temporal split ──────────────────────────────────────────
    # test  = last item
    # val   = second-to-last item  (history = everything before it)
    # train = sliding window over everything before the val item
    train_seqs, val_seqs, test_seqs = {}, {}, {}
    for user, seq in user_sequences.items():
        if len(seq) < 3:
            continue
        train_seqs[user] = seq[:-2]
        val_seqs[user]   = seq[:-1]
        test_seqs[user]  = seq

    # ── item sampling frequencies for Yi et al. correction ───────────────────
    counts = np.zeros(n_items + 1, dtype=np.float64)
    for seq in train_seqs.values():
        for item in seq:
            counts[item] += 1
    total = counts.sum()
    item_freqs = (counts / total).astype(np.float32)

    # ── stats ─────────────────────────────────────────────────────────────────
    avg_len = np.mean([len(s) for s in train_seqs.values()])
    print(f"\nDataset stats after filtering:")
    print(f"  Users        : {n_users:>10,}")
    print(f"  Items        : {n_items:>10,}")
    print(f"  Interactions : {len(ratings):>10,}")
    print(f"  Genres       : {n_genres:>10}")
    print(f"  Feature dim  : {feature_dim:>10}")
    print(f"  Train users  : {len(train_seqs):>10,}")
    print(f"  Avg seq len  : {avg_len:>10.1f}")

    # ── save ──────────────────────────────────────────────────────────────────
    print("\nSaving processed data…")
    np.save(out_dir / "item_features.npy", item_features)
    np.save(out_dir / "item_freqs.npy",    item_freqs)

    with open(out_dir / "sequences.pkl", "wb") as f:
        pickle.dump({"train": train_seqs, "val": val_seqs, "test": test_seqs}, f)

    vocab = {
        "user2idx": user2idx, "item2idx": item2idx,
        "genre2idx": genre2idx,
        "n_users": n_users, "n_items": n_items,
        "n_genres": n_genres, "feature_dim": feature_dim,
    }
    with open(out_dir / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)

    print(f"Done. Saved to {out_dir}/")
    return vocab


if __name__ == "__main__":
    preprocess()
