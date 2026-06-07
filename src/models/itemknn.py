"""Item-based KNN with cosine similarity on the user-item matrix.

Score(u, j) = sum over i in user_history(u) of sim(i, j) (with optional
shrinkage).

Реализация чанковая: матрица item-item similarity никогда полностью не
материализуется, обработка по `chunk_rows` айтемов за раз. Это позволяет
работать с большим n_items (82K+) при ограниченной RAM.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, diags

from .base import BaseRecommender


class ItemKNNRecommender(BaseRecommender):
    name = "ItemKNN"

    def __init__(self, n_users: int, n_items: int, k_neighbors: int = 100,
                 shrink: float = 100.0, chunk_rows: int = 1024):
        super().__init__(n_users, n_items)
        self.k_neighbors = k_neighbors
        self.shrink = float(shrink)
        self.chunk_rows = int(chunk_rows)
        self.sim: csr_matrix | None = None
        self.train_csr: csr_matrix | None = None

    def fit(self, train_csr: csr_matrix, **kwargs) -> "ItemKNNRecommender":
        train_csr = train_csr.tocsr().astype(np.float32)
        self.train_csr = train_csr

        iu = train_csr.T.tocsr()  # [n_items, n_users]

        sq = iu.multiply(iu)
        norms = np.sqrt(np.asarray(sq.sum(axis=1)).ravel()).astype(np.float32)
        norms_safe = np.maximum(norms, 1e-9)
        iu_norm = diags(1.0 / norms_safe).dot(iu).tocsr()

        n = iu.shape[0]
        k = min(self.k_neighbors, max(n - 1, 1))
        shrink = self.shrink

        rows_all: list[np.ndarray] = []
        cols_all: list[np.ndarray] = []
        data_all: list[np.ndarray] = []

        # Транспонируем один раз для чанковых перемножений
        iu_norm_T = iu_norm.T.tocsr()
        iu_T = iu.T.tocsr()

        for start in range(0, n, self.chunk_rows):
            end = min(start + self.chunk_rows, n)

            # Косинусная похожесть для строк [start:end]
            sim_chunk = (iu_norm[start:end] @ iu_norm_T).toarray().astype(np.float32)

            # Shrinkage по числу совместных пользователей
            if shrink > 0:
                co_chunk = (iu[start:end] @ iu_T).toarray().astype(np.float32)
                sim_chunk *= co_chunk / (co_chunk + shrink + 1e-9)
                del co_chunk

            # Обнуление диагонали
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
