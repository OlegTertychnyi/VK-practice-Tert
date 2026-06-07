"""Data loading, splitting, reindexing utilities for VK-LSVD."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from .config import Paths

log = logging.getLogger(__name__)


# Columns we actually need from the interactions parquet.
INTERACTION_COLS = [
    "user_id", "item_id",
    "place", "platform", "agent",
    "timespent", "like", "dislike", "share", "bookmark",
    "click_on_author", "open_comments",
]


@dataclass
class Dataset:
    """Reindexed and CSR-prepared dataset bundle."""
    train_csr: csr_matrix              # binary user x item positives (train)
    train_conf: csr_matrix             # confidence-weighted (for ALS)
    val_csr: csr_matrix                # positives only
    test_csr: csr_matrix               # positives only

    user_id_to_idx: dict[int, int]
    item_id_to_idx: dict[int, int]
    idx_to_user_id: np.ndarray
    idx_to_item_id: np.ndarray

    item_train_count: np.ndarray       # num train interactions per item idx
    user_train_count: np.ndarray       # num train interactions per user idx

    item_meta: pl.DataFrame            # by item_idx (sorted): item_id, author_id, duration
    user_meta: pl.DataFrame            # by user_idx (sorted): user_id, age, gender, geo
    item_embeddings: np.ndarray        # shape [n_items, 64], float32
    item_emb_index: np.ndarray         # item idx for each row of embeddings (==arange)

    val_full_df: pl.DataFrame          # raw val rows (for segment analysis)
    test_full_df: pl.DataFrame         # raw test rows

    @property
    def n_users(self) -> int:
        return self.train_csr.shape[0]

    @property
    def n_items(self) -> int:
        return self.train_csr.shape[1]


def _is_positive(df: pl.DataFrame, completion_threshold: float,
                 use_like: bool, use_bookmark: bool, use_share: bool) -> pl.Series:
    """Vectorized positive-label rule."""
    duration = pl.col("duration").cast(pl.Float32).clip(lower_bound=1.0)
    completion = pl.col("timespent").cast(pl.Float32) / duration
    expr = (completion >= completion_threshold)
    if use_like:
        expr = expr | pl.col("like")
    if use_bookmark:
        expr = expr | pl.col("bookmark")
    if use_share:
        expr = expr | pl.col("share")
    return df.select(expr.alias("pos"))["pos"]


def _confidence(df: pl.DataFrame) -> pl.Series:
    """Confidence weights for ALS (log-spent + bonuses, dislikes penalize)."""
    expr = (
        pl.lit(1.0)
        + (pl.col("timespent").cast(pl.Float32) + 1.0).log()
        + 5.0 * pl.col("like").cast(pl.Float32)
        + 3.0 * pl.col("bookmark").cast(pl.Float32)
        + 3.0 * pl.col("share").cast(pl.Float32)
        - 5.0 * pl.col("dislike").cast(pl.Float32)
    ).clip(lower_bound=1.0)
    return df.select(expr.alias("c"))["c"]


def _read_week(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path, columns=INTERACTION_COLS)


def load_split_dataframes(
    paths: Paths,
    n_train_weeks: int,
    val_week: int,
    test_week: int,
    item_durations: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Load train/val/test interaction frames according to week-based GTS.

    Layout in HF repo for subsamples:
      subsamples/<name>/train/week_{00..24}.parquet
      subsamples/<name>/validation/week_25.parquet

    We re-split: weeks 0..(n_train_weeks-1) -> train, week val_week -> val,
    week test_week -> test (test_week=25 lives under validation/).
    """
    train_files = [paths.train_dir / f"week_{i:02d}.parquet" for i in range(n_train_weeks)]
    val_file = paths.train_dir / f"week_{val_week:02d}.parquet"
    test_file = paths.val_dir / f"week_{test_week:02d}.parquet"

    log.info("Reading %d train week files from %s", len(train_files), paths.train_dir)
    train_dfs = [_read_week(p) for p in train_files]
    train_df = pl.concat(train_dfs, how="vertical_relaxed")

    log.info("Reading val week file %s", val_file)
    val_df = _read_week(val_file)

    log.info("Reading test week file %s", test_file)
    test_df = _read_week(test_file)

    # Attach `duration` from items metadata (interactions parquets do not carry it).
    train_df = train_df.join(item_durations, on="item_id", how="left")
    val_df = val_df.join(item_durations, on="item_id", how="left")
    test_df = test_df.join(item_durations, on="item_id", how="left")

    return train_df, val_df, test_df


def build_dataset(
    paths: Paths,
    n_train_weeks: int = 24,
    val_week: int = 24,
    test_week: int = 25,
    completion_threshold: float = 0.5,
    use_like: bool = True,
    use_bookmark: bool = True,
    use_share: bool = True,
) -> Dataset:
    """End-to-end build: read, filter, reindex, build CSR matrices."""
    items_meta = pl.read_parquet(paths.items_meta)
    users_meta = pl.read_parquet(paths.users_meta)

    item_durations = items_meta.select(["item_id", "duration"]).with_columns(
        pl.col("duration").cast(pl.Int32)
    )

    train_df, val_df, test_df = load_split_dataframes(
        paths, n_train_weeks, val_week, test_week, item_durations
    )

    log.info("Filtering positives (completion>=%.2f, like=%s, bookmark=%s, share=%s)",
             completion_threshold, use_like, use_bookmark, use_share)
    train_df = train_df.with_columns(
        _is_positive(train_df, completion_threshold, use_like, use_bookmark, use_share).alias("pos"),
        _confidence(train_df).alias("conf"),
    )
    val_df = val_df.with_columns(
        _is_positive(val_df, completion_threshold, use_like, use_bookmark, use_share).alias("pos")
    )
    test_df = test_df.with_columns(
        _is_positive(test_df, completion_threshold, use_like, use_bookmark, use_share).alias("pos")
    )

    train_pos = train_df.filter(pl.col("pos"))
    val_pos = val_df.filter(pl.col("pos"))
    test_pos = test_df.filter(pl.col("pos"))

    log.info("Positives: train=%d, val=%d, test=%d",
             train_pos.height, val_pos.height, test_pos.height)

    # Reindex: only users/items present in train get an index. Val/test rows
    # that reference unknown users/items are filtered out (they cannot be
    # served by collaborative models anyway). Cold-start items are kept via
    # content-only models in evaluation but only on train item index.
    unique_users = train_pos.select("user_id").unique().sort("user_id")["user_id"].to_numpy()
    unique_items = train_pos.select("item_id").unique().sort("item_id")["item_id"].to_numpy()

    user_id_to_idx = {int(u): i for i, u in enumerate(unique_users)}
    item_id_to_idx = {int(it): i for i, it in enumerate(unique_items)}

    log.info("Unique train users=%d, items=%d", len(user_id_to_idx), len(item_id_to_idx))

    def _to_idx(df: pl.DataFrame) -> pl.DataFrame:
        u = pl.DataFrame({"user_id": list(user_id_to_idx.keys()),
                          "u_idx": list(user_id_to_idx.values())},
                         schema={"user_id": pl.UInt32, "u_idx": pl.Int64})
        i = pl.DataFrame({"item_id": list(item_id_to_idx.keys()),
                          "i_idx": list(item_id_to_idx.values())},
                         schema={"item_id": pl.UInt32, "i_idx": pl.Int64})
        return df.join(u, on="user_id", how="inner").join(i, on="item_id", how="inner")

    train_idx = _to_idx(train_pos)
    val_idx = _to_idx(val_pos)
    test_idx = _to_idx(test_pos)

    n_u, n_i = len(user_id_to_idx), len(item_id_to_idx)

    def _csr(df: pl.DataFrame, value_col: str | None = None) -> csr_matrix:
        if df.height == 0:
            return csr_matrix((n_u, n_i), dtype=np.float32)
        rows = df["u_idx"].to_numpy()
        cols = df["i_idx"].to_numpy()
        if value_col is None:
            data = np.ones(df.height, dtype=np.float32)
        else:
            data = df[value_col].cast(pl.Float32).to_numpy().astype(np.float32)
        m = csr_matrix((data, (rows, cols)), shape=(n_u, n_i))
        m.sum_duplicates()
        # Binarize for non-confidence matrices.
        if value_col is None:
            m.data = np.minimum(m.data, 1.0)
        return m

    train_csr = _csr(train_idx)
    train_conf = _csr(train_idx, value_col="conf")
    val_csr = _csr(val_idx)
    test_csr = _csr(test_idx)

    item_train_count = np.asarray(train_csr.sum(axis=0)).ravel().astype(np.int64)
    user_train_count = np.asarray(train_csr.sum(axis=1)).ravel().astype(np.int64)

    # Item / user metadata aligned to indices.
    item_id_to_idx_i64 = {int(k): int(v) for k, v in item_id_to_idx.items()}
    user_id_to_idx_i64 = {int(k): int(v) for k, v in user_id_to_idx.items()}

    item_meta_aligned = (
        items_meta
        .filter(pl.col("item_id").is_in(list(item_id_to_idx.keys())))
        .with_columns(
            pl.col("item_id").cast(pl.Int64).replace_strict(item_id_to_idx_i64).alias("i_idx")
        )
        .sort("i_idx")
    )

    user_meta_aligned = (
        users_meta
        .filter(pl.col("user_id").is_in(list(user_id_to_idx.keys())))
        .with_columns(
            pl.col("user_id").cast(pl.Int64).replace_strict(user_id_to_idx_i64).alias("u_idx")
        )
        .sort("u_idx")
    )

    # Embeddings -- keep only those for items present in train, in idx order.
    log.info("Loading item embeddings from %s", paths.item_embeddings)
    npz = np.load(paths.item_embeddings)
    emb_item_ids = npz["item_id"]
    emb_vectors = npz["embedding"].astype(np.float32)
    id_to_row = {int(it): r for r, it in enumerate(emb_item_ids)}

    # Rows for items in train idx, indexed by i_idx.
    aligned_emb = np.zeros((n_i, emb_vectors.shape[1]), dtype=np.float32)
    found = 0
    for item_id, i_idx in item_id_to_idx.items():
        row = id_to_row.get(int(item_id))
        if row is not None:
            aligned_emb[i_idx] = emb_vectors[row]
            found += 1
    log.info("Aligned embeddings: %d / %d items have content vectors", found, n_i)

    # Pre-attach u_idx / i_idx to val/test full frames for per-segment analysis.
    val_full = val_idx
    test_full = test_idx

    return Dataset(
        train_csr=train_csr.tocsr(),
        train_conf=train_conf.tocsr(),
        val_csr=val_csr.tocsr(),
        test_csr=test_csr.tocsr(),
        user_id_to_idx=user_id_to_idx,
        item_id_to_idx=item_id_to_idx,
        idx_to_user_id=unique_users,
        idx_to_item_id=unique_items,
        item_train_count=item_train_count,
        user_train_count=user_train_count,
        item_meta=item_meta_aligned,
        user_meta=user_meta_aligned,
        item_embeddings=aligned_emb,
        item_emb_index=np.arange(n_i, dtype=np.int64),
        val_full_df=val_full,
        test_full_df=test_full,
    )


def save_dataset(ds: Dataset, cache_dir: Path) -> None:
    """Cache the dataset bundle on disk for fast re-loads."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    from scipy.sparse import save_npz
    save_npz(cache_dir / "train_csr.npz", ds.train_csr)
    save_npz(cache_dir / "train_conf.npz", ds.train_conf)
    save_npz(cache_dir / "val_csr.npz", ds.val_csr)
    save_npz(cache_dir / "test_csr.npz", ds.test_csr)
    np.savez_compressed(
        cache_dir / "indexers.npz",
        idx_to_user_id=ds.idx_to_user_id,
        idx_to_item_id=ds.idx_to_item_id,
        item_train_count=ds.item_train_count,
        user_train_count=ds.user_train_count,
        item_embeddings=ds.item_embeddings,
    )
    ds.item_meta.write_parquet(cache_dir / "item_meta.parquet")
    ds.user_meta.write_parquet(cache_dir / "user_meta.parquet")
    ds.val_full_df.write_parquet(cache_dir / "val_full.parquet")
    ds.test_full_df.write_parquet(cache_dir / "test_full.parquet")


def load_cached_dataset(cache_dir: Path) -> Dataset:
    from scipy.sparse import load_npz
    train_csr = load_npz(cache_dir / "train_csr.npz").tocsr()
    train_conf = load_npz(cache_dir / "train_conf.npz").tocsr()
    val_csr = load_npz(cache_dir / "val_csr.npz").tocsr()
    test_csr = load_npz(cache_dir / "test_csr.npz").tocsr()
    npz = np.load(cache_dir / "indexers.npz")
    idx_to_user_id = npz["idx_to_user_id"]
    idx_to_item_id = npz["idx_to_item_id"]
    user_id_to_idx = {int(u): i for i, u in enumerate(idx_to_user_id)}
    item_id_to_idx = {int(it): i for i, it in enumerate(idx_to_item_id)}
    return Dataset(
        train_csr=train_csr,
        train_conf=train_conf,
        val_csr=val_csr,
        test_csr=test_csr,
        user_id_to_idx=user_id_to_idx,
        item_id_to_idx=item_id_to_idx,
        idx_to_user_id=idx_to_user_id,
        idx_to_item_id=idx_to_item_id,
        item_train_count=npz["item_train_count"],
        user_train_count=npz["user_train_count"],
        item_meta=pl.read_parquet(cache_dir / "item_meta.parquet"),
        user_meta=pl.read_parquet(cache_dir / "user_meta.parquet"),
        item_embeddings=npz["item_embeddings"],
        item_emb_index=np.arange(len(idx_to_item_id), dtype=np.int64),
        val_full_df=pl.read_parquet(cache_dir / "val_full.parquet"),
        test_full_df=pl.read_parquet(cache_dir / "test_full.parquet"),
    )
