"""Top-K ranking metrics implemented vectorized over (n_users, K).

Each metric takes:
    pred_items : np.ndarray int64, shape [n_users, K]  -- recommended item ids.
    relevant   : list[set[int]] | dict[int, set[int]]
                  -- for each user, the set of held-out (test) item ids.

We build an ``in_top_k`` boolean matrix of shape [n_users, K] once and reuse it
across metrics for speed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


def build_hits(pred_items: np.ndarray, relevant_sets: Sequence[set[int]]) -> np.ndarray:
    """[n_users, K] boolean array: True if pred_items[u, k] in relevant_sets[u]."""
    n_u, K = pred_items.shape
    hits = np.zeros((n_u, K), dtype=bool)
    for u in range(n_u):
        rel = relevant_sets[u]
        if not rel:
            continue
        row = pred_items[u]
        hits[u] = np.fromiter((int(x) in rel for x in row), count=K, dtype=bool)
    return hits


def hit_rate_at_k(hits: np.ndarray, k: int) -> float:
    return float(hits[:, :k].any(axis=1).mean())


def recall_at_k(hits: np.ndarray, relevant_sets: Sequence[set[int]], k: int) -> float:
    n_rel = np.array([len(r) for r in relevant_sets], dtype=np.float64)
    n_rel = np.maximum(n_rel, 1.0)
    rec = hits[:, :k].sum(axis=1) / n_rel
    return float(rec.mean())


def precision_at_k(hits: np.ndarray, k: int) -> float:
    return float(hits[:, :k].sum(axis=1).mean() / k)


def mrr_at_k(hits: np.ndarray, k: int) -> float:
    """Mean reciprocal rank of the first hit in top-K."""
    n_u, K = hits.shape
    K = min(K, k)
    ranks = np.argmax(hits[:, :K], axis=1) + 1
    has_hit = hits[:, :K].any(axis=1)
    rr = np.where(has_hit, 1.0 / ranks, 0.0)
    return float(rr.mean())


def ndcg_at_k(hits: np.ndarray, relevant_sets: Sequence[set[int]], k: int) -> float:
    """NDCG@K with binary gains."""
    n_u, K = hits.shape
    K = min(K, k)
    discounts = 1.0 / np.log2(np.arange(2, K + 2))
    dcg = (hits[:, :K].astype(np.float64) * discounts).sum(axis=1)
    n_rel = np.array([len(r) for r in relevant_sets], dtype=np.int64)
    idcg = np.array([discounts[: min(r, K)].sum() if r > 0 else 1.0 for r in n_rel])
    ndcg = dcg / np.maximum(idcg, 1e-12)
    return float(ndcg.mean())


def map_at_k(hits: np.ndarray, relevant_sets: Sequence[set[int]], k: int) -> float:
    """Mean Average Precision@K (binary relevance)."""
    n_u, K = hits.shape
    K = min(K, k)
    h = hits[:, :K].astype(np.float64)
    cum = h.cumsum(axis=1)
    pos_at_k = np.arange(1, K + 1)
    precisions = cum / pos_at_k
    ap_num = (precisions * h).sum(axis=1)
    n_rel = np.array([len(r) for r in relevant_sets], dtype=np.float64)
    ap = ap_num / np.maximum(np.minimum(n_rel, K), 1.0)
    return float(ap.mean())


def coverage_at_k(pred_items: np.ndarray, n_items: int, k: int) -> float:
    """Item coverage: unique items recommended within top-K / total items."""
    return float(np.unique(pred_items[:, :k]).size / max(n_items, 1))


def novelty_at_k(pred_items: np.ndarray, item_train_count: np.ndarray, k: int) -> float:
    """Mean popularity rank of recommended items (lower=more popular).

    We return mean log2(1 + popularity_rank). Larger = more novel.
    Popularity rank is computed by descending train count.
    """
    order = np.argsort(-item_train_count, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    rec = pred_items[:, :k].ravel()
    return float(np.log2(1.0 + rank[rec]).mean())


@dataclass
class MetricBundle:
    """Container for one (model, content_variant, segment) measurement."""
    ks: tuple[int, ...]
    values: dict[str, float]

    def add(self, name: str, k: int, value: float) -> None:
        self.values[f"{name}@{k}"] = value

    def as_dict(self) -> dict[str, float]:
        return dict(self.values)


def compute_all(
    pred_items: np.ndarray,
    relevant_sets: Sequence[set[int]],
    n_items: int,
    item_train_count: np.ndarray,
    ks: Iterable[int] = (10, 20, 50, 100),
) -> MetricBundle:
    """Compute the full metric grid for one prediction tensor."""
    ks = tuple(sorted(set(int(k) for k in ks)))
    bundle = MetricBundle(ks=ks, values={})
    pred_items = np.asarray(pred_items, dtype=np.int64)
    K_max = pred_items.shape[1]
    hits_full = build_hits(pred_items, relevant_sets)
    for k in ks:
        if k > K_max:
            continue
        bundle.add("HitRate", k, hit_rate_at_k(hits_full, k))
        bundle.add("Recall", k, recall_at_k(hits_full, relevant_sets, k))
        bundle.add("Precision", k, precision_at_k(hits_full, k))
        bundle.add("NDCG", k, ndcg_at_k(hits_full, relevant_sets, k))
        bundle.add("MAP", k, map_at_k(hits_full, relevant_sets, k))
        bundle.add("MRR", k, mrr_at_k(hits_full, k))
        bundle.add("Coverage", k, coverage_at_k(pred_items, n_items, k))
        bundle.add("Novelty", k, novelty_at_k(pred_items, item_train_count, k))
    return bundle
