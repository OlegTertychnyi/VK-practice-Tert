"""Reciprocal Rank Fusion meta-recommender.

Cormack G., Clarke C., Buettcher S.
'Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.'
SIGIR 2009.

Идея: каждый базовый recommender выдаёт ранжированный список айтемов.
Финальный скор = sum_i  1 / (k_const + rank_i(item))
где rank_i — позиция айтема (1 = первый) в i-м списке.

Параметр-free (кроме k_const=60, стандарт из статьи). Не требует обучения,
устойчив к различию шкал скоров между моделями, эмпирически часто бьёт
взвешенное score fusion.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .base import BaseRecommender


class RRFRecommender(BaseRecommender):
    name = "RRF"

    def __init__(
        self,
        n_users: int,
        n_items: int,
        recommenders,
        k_const: int = 60,
    ):
        super().__init__(n_users, n_items)
        self.recommenders = list(recommenders)
        self.k_const = int(k_const)
        assert len(self.recommenders) >= 2, "RRF needs >=2 recommenders"

    def fit(self, train_csr: csr_matrix, **kwargs) -> "RRFRecommender":
        # компоненты уже обучены — ничего не делаем
        return self

    def score_users(self, user_indices: np.ndarray) -> np.ndarray:
        rrf = None
        for rec in self.recommenders:
            scores = rec.score_users(user_indices)
            # rank[u, i] = позиция айтема i в u-том ранжировании (0 = лучший)
            # argsort(-scores) → indices by descending score
            # argsort of that → rank of each item
            ranks = np.argsort(
                np.argsort(-scores, axis=1, kind="stable"),
                axis=1, kind="stable"
            )
            contrib = (1.0 / (self.k_const + ranks + 1)).astype(np.float32)
            rrf = contrib if rrf is None else rrf + contrib
        return rrf
