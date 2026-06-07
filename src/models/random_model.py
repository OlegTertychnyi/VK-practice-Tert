"""Random baseline."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .base import BaseRecommender


class RandomRecommender(BaseRecommender):
    name = "Random"

    def __init__(self, n_users: int, n_items: int, seed: int = 42):
        super().__init__(n_users, n_items)
        self.rng = np.random.default_rng(seed)

    def fit(self, train_csr: csr_matrix, **kwargs) -> "RandomRecommender":
        return self

    def score_users(self, user_indices: np.ndarray) -> np.ndarray:
        return self.rng.random((len(user_indices), self.n_items), dtype=np.float32)
