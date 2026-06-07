"""Content-based KNN recommender.

We compute item-item similarity on the (already L2-normalized) content
embedding (or any dense feature matrix), keep top-K per row, and score users
by aggregating similarities of items in their train history.

Реализация чанковая: матрица similarity никогда полностью не материализуется,
обработка идёт по `chunk_rows` айтемов за раз. Это позволяет уместиться
в RAM при больших n_items (82K+).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from .base import BaseRecommender


class ContentKNNRecommender(BaseRecommender):
    name = "ContentKNN"

    def __init__(self, n_users: int, n_items: int, k_neighbors: int = 100,
                 chunk_rows: int = 2048):
        super().__init__(n_users, n_items)
        self.k_neighbors = k_neighbors
        self.chunk_rows = int(chunk_rows)
        self.sim: csr_matrix | None = None
        self.train_csr: csr_matrix | None = None

    def fit(
        self,
        train_csr: csr_matrix,
        item_features: np.ndarray | None = None,
        **kwargs,
    ) -> "ContentKNNRecommender":
        if item_features is None:
            raise ValueError("ContentKNNRecommender requires `item_features` (dense L2-normalized).")
        self.train_csr = train_csr.tocsr().astype(np.float32)

        feats = np.ascontiguousarray(item_features, dtype=np.float32)
        n = feats.shape[0]
        k = min(self.k_neighbors, max(n - 1, 1))

        rows_all: list[np.ndarray] = []
        cols_all: list[np.ndarray] = []
        data_all: list[np.ndarray] = []

        # Транспонируем один раз
        feats_T = feats.T

        for start in range(0, n, self.chunk_rows):
            end = min(start + self.chunk_rows, n)
            # sim_chunk: [chunk, n] — допустимо при разумном chunk_rows
            sim_chunk = feats[start:end] @ feats_T

            # Обнуляем диагональ в чанке
            for i, idx in enumerate(range(start, end)):
                sim_chunk[i, idx] = 0.0

            # Top-K per row
            if k < n:
                top_idx = np.argpartition(-sim_chunk, kth=k - 1, axis=1)[:, :k]
            else:
                top_idx = np.tile(np.arange(n), (end - start, 1))

            rows_local = np.repeat(np.arange(end - start), top_idx.shape[1])
            rows_global = rows_local + start
            cols = top_idx.ravel()
            data = sim_chunk[rows_local, cols].astype(np.float32)

            rows_all.append(rows_global)
            cols_all.append(cols)
            data_all.append(data)

            del sim_chunk

        rows = np.concatenate(rows_all)
        cols = np.concatenate(cols_all)
        data = np.concatenate(data_all)
        self.sim = csr_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
        return self

    def score_users(self, user_indices: np.ndarray) -> np.ndarray:
        assert self.sim is not None and self.train_csr is not None
        rows = self.train_csr[user_indices]
        scores = (rows @ self.sim).toarray().astype(np.float32)
        return scores
