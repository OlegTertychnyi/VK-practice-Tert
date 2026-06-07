"""Item content feature builders.

We support several content variants that all derive from VK-LSVD metadata:

- semantic slices  : Matryoshka-style slices of the 64-dim production embedding,
                     interpreted as different semantic granularities (coarse /
                     mid / fine / cumulative).
- author one-hot   : sparse author_id indicator (one-hot per author bucket).
- duration buckets : sparse one-hot of bucketized video duration.
- combo            : horizontal stack of (cum32 semantic + author + format).

All variants return a ``scipy.sparse.csr_matrix`` of shape ``[n_items, n_features]``
suitable for LightFM's ``item_features`` argument and for ContentKNN.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, hstack, identity


# Identity-style appended at the end so LightFM also has a "self" indicator.
DEFAULT_DURATION_BUCKETS = (0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 256)


@dataclass
class ContentMatrix:
    """Bundle of an item-feature matrix and a dense vector view (when applicable)."""
    sparse: csr_matrix              # [n_items, n_features], used by LightFM
    dense: np.ndarray | None        # [n_items, dim] dense matrix for KNN; None if pure-sparse
    name: str
    n_features: int


def _l2_normalize(x: np.ndarray, axis: int = 1, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def slice_semantic(item_embeddings: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Take embedding columns [lo, hi) and L2-normalize."""
    sl = item_embeddings[:, lo:hi].astype(np.float32, copy=True)
    return _l2_normalize(sl)


def build_author_features(item_meta: pl.DataFrame, n_items: int) -> csr_matrix:
    """One-hot author_id (after dense reindex of authors)."""
    author_ids = item_meta.sort("i_idx")["author_id"].to_numpy()
    unique_authors, author_idx = np.unique(author_ids, return_inverse=True)
    rows = np.arange(n_items, dtype=np.int64)
    cols = author_idx.astype(np.int64)
    data = np.ones(n_items, dtype=np.float32)
    return csr_matrix((data, (rows, cols)), shape=(n_items, len(unique_authors)))


def build_duration_features(
    item_meta: pl.DataFrame,
    n_items: int,
    bins: tuple[int, ...] = DEFAULT_DURATION_BUCKETS,
) -> csr_matrix:
    """Bucketize duration (seconds) into one-hot bins."""
    dur = item_meta.sort("i_idx")["duration"].to_numpy().astype(np.int32)
    bin_edges = np.array(bins, dtype=np.int32)
    bucket = np.searchsorted(bin_edges, dur, side="right") - 1
    bucket = np.clip(bucket, 0, len(bin_edges) - 1)
    rows = np.arange(n_items, dtype=np.int64)
    data = np.ones(n_items, dtype=np.float32)
    return csr_matrix((data, (rows, bucket.astype(np.int64))), shape=(n_items, len(bin_edges)))


def build_content_matrix(
    variant: dict[str, Any],
    item_embeddings: np.ndarray,
    item_meta: pl.DataFrame,
    add_identity: bool = False,
) -> ContentMatrix:
    """Build a ContentMatrix for the given variant config.

    Variant schema (see configs/default.yaml):
        {name: str, kind: 'none'|'semantic'|'author'|'format'|'combo',
         slice: [lo, hi]?}

    For LightFM, ``add_identity`` appends an identity matrix so each item also
    has a self-indicator feature; this keeps the model expressive when the
    handed-in features are coarse or low-dimensional.
    """
    n_items = item_embeddings.shape[0]
    name = variant["name"]
    kind = variant["kind"]

    if kind == "none":
        # Pure CF: only identity (each item is its own feature).
        ident = identity(n_items, format="csr", dtype=np.float32)
        return ContentMatrix(sparse=ident, dense=None, name=name, n_features=n_items)

    if kind == "semantic":
        lo, hi = variant.get("slice", [0, item_embeddings.shape[1]])
        dense = slice_semantic(item_embeddings, lo, hi)
        sparse = csr_matrix(dense)
        if add_identity:
            sparse = hstack([sparse, identity(n_items, format="csr", dtype=np.float32)],
                            format="csr")
        return ContentMatrix(sparse=sparse, dense=dense, name=name, n_features=sparse.shape[1])

    if kind == "author":
        sparse = build_author_features(item_meta, n_items)
        if add_identity:
            sparse = hstack([sparse, identity(n_items, format="csr", dtype=np.float32)],
                            format="csr")
        return ContentMatrix(sparse=sparse, dense=None, name=name, n_features=sparse.shape[1])

    if kind == "format":
        sparse = build_duration_features(item_meta, n_items)
        if add_identity:
            sparse = hstack([sparse, identity(n_items, format="csr", dtype=np.float32)],
                            format="csr")
        return ContentMatrix(sparse=sparse, dense=None, name=name, n_features=sparse.shape[1])

    if kind == "combo":
        lo, hi = variant.get("slice", [0, 32])
        sem_dense = slice_semantic(item_embeddings, lo, hi)
        sem = csr_matrix(sem_dense)
        author = build_author_features(item_meta, n_items)
        fmt = build_duration_features(item_meta, n_items)
        parts = [sem, author, fmt]
        if add_identity:
            parts.append(identity(n_items, format="csr", dtype=np.float32))
        sparse = hstack(parts, format="csr")
        return ContentMatrix(sparse=sparse, dense=sem_dense, name=name, n_features=sparse.shape[1])

    raise ValueError(f"Unknown content variant kind: {kind!r}")
