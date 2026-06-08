"""
Standalone metric helpers used by the ablation script.
"""

import numpy as np


def recall_at_k(recommended: list[int], target: int, k: int) -> float:
    return float(target in recommended[:k])


def ndcg_at_k(recommended: list[int], target: int, k: int) -> float:
    top_k = recommended[:k]
    if target not in top_k:
        return 0.0
    rank = top_k.index(target) + 1   # 1-based
    return 1.0 / np.log2(rank + 1)


def evaluate_batch(
    scores: np.ndarray,       # (B, N)  similarity scores
    targets: np.ndarray,      # (B,)    ground-truth item indices (into N)
    ks: list[int] = [10, 50],
) -> dict[str, float]:
    results: dict[str, list[float]] = {f"Recall@{k}": [] for k in ks}
    results.update({f"NDCG@{k}": [] for k in ks})

    topk_max  = max(ks)
    top_items = np.argsort(-scores, axis=1)[:, :topk_max]   # (B, max_k)

    for i, target in enumerate(targets):
        row = top_items[i].tolist()
        for k in ks:
            results[f"Recall@{k}"].append(recall_at_k(row, target, k))
            results[f"NDCG@{k}"].append(ndcg_at_k(row, target, k))

    return {k: float(np.mean(v)) for k, v in results.items()}
