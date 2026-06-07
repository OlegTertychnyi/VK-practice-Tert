"""Most-popular baseline (returns the same scores for every user)."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .base import BaseRecommender


class MostPopularRecommender(BaseRecommender):
    name = "MostPopular"

    def __init__(self, n_users: int, n_items: int):
        super().__init__(n_users, n_items)
        self.popularity: np.ndarray | None = None

    def fit(self, train_csr: csr_matrix, **kwargs) -> "MostPopularRecommender":
        pop = np.asarray(train_csr.sum(axis=0)).ravel().astype(np.float32)
        self.popularity = pop
        return self

    def score_users(self, user_indices: np.ndarray) -> np.ndarray:
        assert self.popularity is not None
        return np.broadcast_to(self.popularity, (len(user_indices), self.n_items)).copy()
