"""Download a single VK-LSVD subset from the Hugging Face Hub.

Usage:
    python scripts/01_download.py --subset up0.001_ip0.001 \
        [--n-train-weeks 25] [--with-test]

Only the files we actually need are pulled (interactions + users / items
metadata + item embeddings). Total volume for ``up0.001_ip0.001`` is ~1 GB.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import hf_hub_download  # noqa: E402

from src.config import load_config, make_paths  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("download")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--subset", default=None,
                   help="Subset name (overrides config). e.g. up0.001_ip0.001")
    p.add_argument("--n-train-weeks", type=int, default=25,
                   help="Number of train week files to download (0..n-1).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    subset = args.subset or cfg["data"]["subset"]
    paths = make_paths(subset, local_dir=cfg["data"]["local_dir"])
    repo = cfg["data"]["hf_repo"]

    paths.local_dir.mkdir(parents=True, exist_ok=True)

    files: list[str] = []
    files += [f"subsamples/{subset}/train/week_{i:02d}.parquet"
              for i in range(args.n_train_weeks)]
    files += [f"subsamples/{subset}/validation/week_25.parquet"]
    files += [
        "metadata/users_metadata.parquet",
        "metadata/items_metadata.parquet",
        "metadata/item_embeddings.npz",
    ]

    log.info("Downloading %d files from %s -> %s", len(files), repo, paths.local_dir)
    for fn in files:
        local = hf_hub_download(
            repo_id=repo,
            repo_type="dataset",
            filename=fn,
            local_dir=str(paths.local_dir),
        )
        log.info("  %s", local)

    log.info("Done.")


if __name__ == "__main__":
    main()
