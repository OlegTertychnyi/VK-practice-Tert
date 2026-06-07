"""ALS wrapper around the `implicit` library."""
from __future__ import annotations

import logging

import numpy as np
from scipy.sparse import csr_matrix

from .base import BaseRecommender

log = logging.getLogger(__name__)


class ALSRecommender(BaseRecommender):
    name = "ALS"

    def __init__(
        self,
        n_users: int,
        n_items: int,
        factors: int = 128,
        regularization: float = 0.01,
        iterations: int = 15,
        alpha: float = 40.0,
        seed: int = 42,
        use_gpu: bool = False,
    ):
        super().__init__(n_users, n_items)
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.alpha = alpha
        self.seed = seed
        self.use_gpu = use_gpu
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None

    def fit(self, train_csr: csr_matrix, **kwargs) -> "ALSRecommender":
        from implicit.als import AlternatingLeastSquares

        # Use confidence matrix if provided, else binary scaled by alpha.
        conf_csr = kwargs.get("conf_csr", None)
        if conf_csr is None:
            conf = train_csr.astype(np.float32).copy()
            conf.data = 1.0 + self.alpha * conf.data
        else:
            conf = conf_csr.astype(np.float32)

        model = AlternatingLeastSquares(
            factors=self.factors,
            regularization=self.regularization,
            iterations=self.iterations,
            random_state=self.seed,
            use_gpu=self.use_gpu,
            calculate_training_loss=False,
        )
        # `implicit` expects user-item CSR.
        model.fit(conf, show_progress=False)
        self.user_factors = np.asarray(model.user_factors, dtype=np.float32)
        self.item_factors = np.asarray(model.item_factors, dtype=np.float32)
        return self

    def score_users(self, user_indices: np.ndarray) -> np.ndarray:
        assert self.user_factors is not None and self.item_factors is not None
        return (self.user_factors[user_indices] @ self.item_factors.T).astype(np.float32)
