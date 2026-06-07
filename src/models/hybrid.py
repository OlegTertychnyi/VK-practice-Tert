"""Late-fusion hybrid: weighted sum of two recommenders' scores.

Both component recommenders must already be fit. Scores are min-max normalized
per user (per row) to bring them onto a comparable scale before mixing.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .base import BaseRecommender


def _row_minmax(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    mn = x.min(axis=1, keepdims=True)
    mx = x.max(axis=1, keepdims=True)
    return (x - mn) / np.maximum(mx - mn, eps)


class HybridLateFusion(BaseRecommender):
    name = "Hybrid"

    def __init__(self, model_a: BaseRecommender, model_b: BaseRecommender, alpha: float = 0.5):
        super().__init__(model_a.n_users, model_a.n_items)
        if (model_a.n_users, model_a.n_items) != (model_b.n_users, model_b.n_items):
            raise ValueError("Component models must share user/item dimensions.")
        self.model_a = model_a
        self.model_b = model_b
        self.alpha = float(alpha)

    def fit(self, train_csr: csr_matrix, **kwargs) -> "HybridLateFusion":
        # Components are pre-fit by the caller.
        return self

    def score_users(self, user_indices: np.ndarray) -> np.ndarray:
        sa = _row_minmax(self.model_a.score_users(user_indices))
        sb = _row_minmax(self.model_b.score_users(user_indices))
        return (self.alpha * sa + (1.0 - self.alpha) * sb).astype(np.float32)
