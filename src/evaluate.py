"""Top-K inference, masking and segmented evaluation."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.sparse import csr_matrix

from .metrics import compute_all, MetricBundle

log = logging.getLogger(__name__)


@dataclass
class EvalSegment:
    """A subset of users to evaluate on (with held-out item sets)."""
    name: str
    user_indices: np.ndarray         # ints into [0, n_users)
    relevant_sets: list[set[int]]    # held-out item idx for each user (aligned)


def build_relevant_sets(eval_csr: csr_matrix) -> list[set[int]]:
    """For each user (row), the set of relevant item indices."""
    eval_csr = eval_csr.tocsr()
    out: list[set[int]] = []
    for u in range(eval_csr.shape[0]):
        start, end = eval_csr.indptr[u], eval_csr.indptr[u + 1]
        out.append(set(int(i) for i in eval_csr.indices[start:end]))
    return out


def filter_users_with_relevant(relevant_sets: list[set[int]]) -> np.ndarray:
    """Indices of users that have at least one held-out item."""
    return np.array([u for u, s in enumerate(relevant_sets) if len(s) > 0],
                    dtype=np.int64)


def make_train_mask(train_csr: csr_matrix) -> csr_matrix:
    """Train-time positives, used to mask out already-seen items in top-K."""
    return train_csr.astype(bool)


def topk_from_scores(scores: np.ndarray, train_mask_row: np.ndarray, k: int) -> np.ndarray:
    """Argpartition top-K scores after masking out already-seen items.

    ``scores`` : [K_eval_users, n_items] dense float
    ``train_mask_row`` : [K_eval_users, n_items] bool, True == hide
    """
    masked = scores.copy()
    masked[train_mask_row] = -np.inf
    n_items = masked.shape[1]
    k = min(k, n_items)
    idx = np.argpartition(-masked, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(masked.shape[0])[:, None]
    sel_scores = masked[rows, idx]
    order = np.argsort(-sel_scores, kind="stable", axis=1)
    return idx[rows, order]


def build_segments(
    user_train_count: np.ndarray,
    relevant_sets: list[set[int]],
    light_q: float = 0.25,
    heavy_q: float = 0.75,
) -> list[EvalSegment]:
    """Construct standard segments for robustness analysis."""
    has_rel = filter_users_with_relevant(relevant_sets)

    counts = user_train_count[has_rel]
    if len(counts) == 0:
        return [EvalSegment("all", has_rel, [relevant_sets[i] for i in has_rel])]
    q_low = np.quantile(counts, light_q)
    q_high = np.quantile(counts, heavy_q)
    light = has_rel[counts <= q_low]
    medium = has_rel[(counts > q_low) & (counts < q_high)]
    heavy = has_rel[counts >= q_high]

    segs = [
        EvalSegment("all", has_rel, [relevant_sets[i] for i in has_rel]),
        EvalSegment("light_users", light, [relevant_sets[i] for i in light]),
        EvalSegment("medium_users", medium, [relevant_sets[i] for i in medium]),
        EvalSegment("heavy_users", heavy, [relevant_sets[i] for i in heavy]),
    ]
    return segs


def cold_item_segment(
    eval_csr: csr_matrix,
    item_train_count: np.ndarray,
    cold_max: int = 5,
) -> list[set[int]]:
    """Per-user relevant sets restricted to cold items (item_train_count<=cold_max)."""
    cold_mask = item_train_count <= cold_max
    cold_set = set(np.flatnonzero(cold_mask).tolist())
    eval_csr = eval_csr.tocsr()
    out = []
    for u in range(eval_csr.shape[0]):
        start, end = eval_csr.indptr[u], eval_csr.indptr[u + 1]
        items = eval_csr.indices[start:end]
        out.append(set(int(i) for i in items if int(i) in cold_set))
    return out


def evaluate_recommender(
    recommender,
    train_csr: csr_matrix,
    eval_csr: csr_matrix,
    item_train_count: np.ndarray,
    user_train_count: np.ndarray,
    ks: Sequence[int],
    user_batch: int = 256,
    light_q: float = 0.25,
    heavy_q: float = 0.75,
    cold_item_max: int = 5,
    extra_segments: bool = True,
) -> dict[str, MetricBundle]:
    """Run top-K recommendation and compute metrics for all segments.

    The recommender object is expected to expose ``score_users(user_idx)`` returning
    a dense [batch, n_items] score matrix. We mask train positives, then take
    top-K once per batch and reuse the same predictions across all segments.
    """
    n_users, n_items = train_csr.shape
    K_max = max(ks)

    relevant_full = build_relevant_sets(eval_csr)
    eval_users = filter_users_with_relevant(relevant_full)

    train_mask = train_csr.tolil(copy=False)

    pred_items = np.zeros((eval_users.size, K_max), dtype=np.int64)
    for start in range(0, eval_users.size, user_batch):
        batch = eval_users[start: start + user_batch]
        scores = recommender.score_users(batch)
        # Build batch train mask (dense bool).
        mask_dense = np.zeros_like(scores, dtype=bool)
        for r, u in enumerate(batch):
            cols = train_csr.indices[train_csr.indptr[u]: train_csr.indptr[u + 1]]
            mask_dense[r, cols] = True
        pred_items[start: start + len(batch)] = topk_from_scores(scores, mask_dense, K_max)

    rel_for_eval = [relevant_full[u] for u in eval_users]
    out: dict[str, MetricBundle] = {}
    out["all"] = compute_all(pred_items, rel_for_eval, n_items, item_train_count, ks)

    if extra_segments:
        # Light / medium / heavy users.
        counts = user_train_count[eval_users]
        q_low = float(np.quantile(counts, light_q)) if counts.size else 0.0
        q_high = float(np.quantile(counts, heavy_q)) if counts.size else 0.0
        light_idx = np.flatnonzero(counts <= q_low)
        medium_idx = np.flatnonzero((counts > q_low) & (counts < q_high))
        heavy_idx = np.flatnonzero(counts >= q_high)
        for seg_name, seg_idx in (("light_users", light_idx),
                                  ("medium_users", medium_idx),
                                  ("heavy_users", heavy_idx)):
            if seg_idx.size == 0:
                continue
            seg_pred = pred_items[seg_idx]
            seg_rel = [rel_for_eval[i] for i in seg_idx]
            out[seg_name] = compute_all(seg_pred, seg_rel, n_items, item_train_count, ks)

        # Cold-start items: keep only cold items in relevant sets.
        cold_rel = cold_item_segment(eval_csr, item_train_count, cold_max=cold_item_max)
        cold_rel_subset = [cold_rel[u] for u in eval_users]
        cold_users_mask = np.array([len(s) > 0 for s in cold_rel_subset])
        if cold_users_mask.any():
            cold_idx = np.flatnonzero(cold_users_mask)
            seg_pred = pred_items[cold_idx]
            seg_rel = [cold_rel_subset[i] for i in cold_idx]
            out["cold_items"] = compute_all(seg_pred, seg_rel, n_items, item_train_count, ks)

    return out
