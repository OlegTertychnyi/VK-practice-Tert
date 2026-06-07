"""Prepare reindexed dataset bundle (CSR matrices + features) for a subset.

Caches everything under ``artifacts/<subset>/`` so subsequent training and
evaluation runs are instant.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, make_paths  # noqa: E402
from src.data import build_dataset, save_dataset  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("prepare")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--subset", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    subset = args.subset or cfg["data"]["subset"]
    paths = make_paths(subset, local_dir=cfg["data"]["local_dir"])

    log.info("Building dataset for subset=%s", subset)
    pos_cfg = cfg["data"]["positive"]
    ds = build_dataset(
        paths,
        n_train_weeks=cfg["data"]["n_train_weeks"],
        val_week=cfg["data"]["val_week"],
        test_week=cfg["data"]["test_week"],
        completion_threshold=pos_cfg["completion_threshold"],
        use_like=pos_cfg["use_like"],
        use_bookmark=pos_cfg["use_bookmark"],
        use_share=pos_cfg["use_share"],
    )
    log.info("n_users=%d  n_items=%d  train_nnz=%d  val_nnz=%d  test_nnz=%d",
             ds.n_users, ds.n_items, ds.train_csr.nnz, ds.val_csr.nnz, ds.test_csr.nnz)
    save_dataset(ds, paths.cache_dir)
    log.info("Cached to %s", paths.cache_dir)


if __name__ == "__main__":
    main()
