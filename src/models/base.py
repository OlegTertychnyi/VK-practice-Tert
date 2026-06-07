"""Base recommender interface used by the evaluation pipeline."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.sparse import csr_matrix


class BaseRecommender(ABC):
    """All recommenders implement ``score_users`` returning [batch, n_items] floats."""

    name: str = "base"

    def __init__(self, n_users: int, n_items: int):
        self.n_users = n_users
        self.n_items = n_items

    @abstractmethod
    def fit(self, train_csr: csr_matrix, **kwargs) -> "BaseRecommender":
        ...

    @abstractmethod
    def score_users(self, user_indices: np.ndarray) -> np.ndarray:
        """Return [len(user_indices), n_items] dense float scores.

        Higher is better. Already-seen items will be masked by the evaluator.
        """
        ...
