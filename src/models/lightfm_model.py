"""LightFM hybrid recommender supporting per-item content features."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .base import BaseRecommender


class LightFMRecommender(BaseRecommender):
    name = "LightFM"

    def __init__(
        self,
        n_users: int,
        n_items: int,
        no_components: int = 64,
        loss: str = "warp",
        epochs: int = 10,
        learning_rate: float = 0.05,
        item_alpha: float = 1e-6,
        user_alpha: float = 1e-6,
        seed: int = 42,
        n_jobs: int = 1,
    ):
        super().__init__(n_users, n_items)
        self.no_components = no_components
        self.loss = loss
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.item_alpha = item_alpha
        self.user_alpha = user_alpha
        self.seed = seed
        self.n_jobs = n_jobs
        self.model = None
        self._item_feats: csr_matrix | None = None
        self._user_biases: np.ndarray | None = None
        self._user_embeddings: np.ndarray | None = None
        self._item_biases: np.ndarray | None = None
        self._item_embeddings: np.ndarray | None = None

    def fit(
        self,
        train_csr: csr_matrix,
        item_features: csr_matrix | None = None,
        **kwargs,
    ) -> "LightFMRecommender":
        from lightfm import LightFM

        self.model = LightFM(
            no_components=self.no_components,
            loss=self.loss,
            learning_rate=self.learning_rate,
            item_alpha=self.item_alpha,
            user_alpha=self.user_alpha,
            random_state=self.seed,
        )
        self._item_feats = item_features
        self.model.fit(
            interactions=train_csr.astype(np.float32),
            item_features=item_features,
            epochs=self.epochs,
            num_threads=self.n_jobs,
            verbose=False,
        )
        # Materialize representations once so scoring is a single matmul.
        ub, ue = self.model.get_user_representations()
        ib, ie = self.model.get_item_representations(features=item_features)
        self._user_biases = np.asarray(ub, dtype=np.float32)
        self._user_embeddings = np.asarray(ue, dtype=np.float32)
        self._item_biases = np.asarray(ib, dtype=np.float32)
        self._item_embeddings = np.asarray(ie, dtype=np.float32)
        return self

    def score_users(self, user_indices: np.ndarray) -> np.ndarray:
        assert self._user_embeddings is not None and self._item_embeddings is not None
        ue = self._user_embeddings[user_indices]                     # [B, d]
        ub = self._user_biases[user_indices][:, None]                # [B, 1]
        scores = ue @ self._item_embeddings.T                        # [B, n_items]
        scores += self._item_biases[None, :]
        scores += ub
        return scores.astype(np.float32)
