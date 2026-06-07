"""BPR-MF wrapper around the `implicit` library."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .base import BaseRecommender


class BPRRecommender(BaseRecommender):
    name = "BPR"

    def __init__(
        self,
        n_users: int,
        n_items: int,
        factors: int = 128,
        learning_rate: float = 0.01,
        regularization: float = 0.01,
        iterations: int = 100,
        seed: int = 42,
    ):
        super().__init__(n_users, n_items)
        self.factors = factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.iterations = iterations
        self.seed = seed
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None

    def fit(self, train_csr: csr_matrix, **kwargs) -> "BPRRecommender":
        from implicit.bpr import BayesianPersonalizedRanking

        model = BayesianPersonalizedRanking(
            factors=self.factors,
            learning_rate=self.learning_rate,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.seed,
            use_gpu=False,
        )
        model.fit(train_csr.astype(np.float32), show_progress=False)
        self.user_factors = np.asarray(model.user_factors, dtype=np.float32)
        self.item_factors = np.asarray(model.item_factors, dtype=np.float32)
        return self

    def score_users(self, user_indices: np.ndarray) -> np.ndarray:
        assert self.user_factors is not None and self.item_factors is not None
        return (self.user_factors[user_indices] @ self.item_factors.T).astype(np.float32)
