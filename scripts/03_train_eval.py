"""Train all configured models and evaluate them on val and test splits.

Each (model, content_variant) pair becomes one row in
``results/experiments_<subset>.csv``. We also persist per-segment metrics for
the final report.
"""
from __future__ import annotations

import argparse
import csv
import gc
import logging
import resource
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, make_paths, RESULTS_DIR  # noqa: E402
from src.data import load_cached_dataset  # noqa: E402
from src.evaluate import evaluate_recommender  # noqa: E402
from src.features import build_content_matrix  # noqa: E402
from src.models import (  # noqa: E402
    ALSRecommender,
    BPRRecommender,
    ContentKNNRecommender,
    HybridLateFusion,
    ItemKNNRecommender,
    LightFMRecommender,
    MostPopularRecommender,
    RandomRecommender,
    RRFRecommender,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train_eval")


@dataclass
class RunResult:
    subset: str
    split: str
    model: str
    content_variant: str
    fit_seconds: float
    eval_seconds: float
    peak_rss_mb: float
    metrics: dict[str, dict[str, float]]  # segment -> metric_name -> value


def _peak_rss_mb() -> float:
    # ru_maxrss is in kilobytes on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _flatten_metrics(rr: RunResult) -> list[dict]:
    rows = []
    for seg, mvals in rr.metrics.items():
        row = {
            "subset": rr.subset,
            "split": rr.split,
            "model": rr.model,
            "content_variant": rr.content_variant,
            "segment": seg,
            "fit_seconds": round(rr.fit_seconds, 3),
            "eval_seconds": round(rr.eval_seconds, 3),
            "peak_rss_mb": round(rr.peak_rss_mb, 1),
        }
        for k, v in mvals.items():
            row[k] = round(float(v), 6)
        rows.append(row)
    return rows


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    keys: list[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--subset", default=None)
    p.add_argument("--split", choices=["val", "test", "both"], default="both")
    p.add_argument("--user-batch", type=int, default=256)
    p.add_argument("--skip", default="",
                   help="Comma-separated list of model names to skip (e.g. LightFM).")
    p.add_argument("--only", default="",
                   help="If set, run only these models (comma-separated).")
    return p.parse_args()


def fit_recommender(builder, train_csr, **fit_kwargs):
    t0 = time.time()
    rec = builder()
    rec.fit(train_csr, **fit_kwargs)
    return rec, time.time() - t0


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    subset = args.subset or cfg["data"]["subset"]
    paths = make_paths(subset, local_dir=cfg["data"]["local_dir"])
    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)

    log.info("Loading cached dataset from %s", paths.cache_dir)
    ds = load_cached_dataset(paths.cache_dir)
    log.info("n_users=%d  n_items=%d  train_nnz=%d  val_nnz=%d  test_nnz=%d",
             ds.n_users, ds.n_items, ds.train_csr.nnz, ds.val_csr.nnz, ds.test_csr.nnz)

    splits = {"val": ds.val_csr, "test": ds.test_csr}
    if args.split != "both":
        splits = {args.split: splits[args.split]}

    ks = cfg["eval"]["ks"]
    seg_cfg = cfg["eval"]["segments"]

    skip = set(s.strip() for s in args.skip.split(",") if s.strip())
    only = set(s.strip() for s in args.only.split(",") if s.strip())

    def is_active(name: str) -> bool:
        if only and name not in only:
            return False
        if name in skip:
            return False
        return True

    # ---------- Build content matrices once -------------------------------
    log.info("Building content matrices (LightFM-ready, with identity).")
    content_variants_lightfm = {
        v["name"]: build_content_matrix(v, ds.item_embeddings, ds.item_meta, add_identity=True)
        for v in cfg["content_variants"]
    }
    log.info("Building content matrices for ContentKNN (semantic-only, dense).")
    content_variants_knn = {
        v["name"]: build_content_matrix(v, ds.item_embeddings, ds.item_meta, add_identity=False)
        for v in cfg["content_variants"]
        if v["kind"] in ("semantic",)  # ContentKNN only on semantic features
    }

    rows_all: list[dict] = []

    # ---------- Pre-fit shared backbones (used for hybrid) ----------------
    backbones: dict[str, object] = {}
    contentknn_models: dict[str, ContentKNNRecommender] = {}
    contentknn_fit_seconds: dict[str, float] = {}

    # ---------- M1: Random ------------------------------------------------
    if is_active("Random"):
        log.info("== Random ==")
        rec, t_fit = fit_recommender(
            lambda: RandomRecommender(ds.n_users, ds.n_items, seed=seed),
            ds.train_csr,
        )
        for split_name, split_csr in splits.items():
            t0 = time.time()
            metrics = evaluate_recommender(
                rec, ds.train_csr, split_csr,
                ds.item_train_count, ds.user_train_count, ks,
                user_batch=args.user_batch,
                light_q=seg_cfg["light_user_quantile"],
                heavy_q=seg_cfg["heavy_user_quantile"],
                cold_item_max=seg_cfg["cold_item_max_train_count"],
            )
            t_eval = time.time() - t0
            rr = RunResult(
                subset=subset, split=split_name, model="Random", content_variant="none",
                fit_seconds=t_fit, eval_seconds=t_eval, peak_rss_mb=_peak_rss_mb(),
                metrics={s: b.as_dict() for s, b in metrics.items()},
            )
            rows_all.extend(_flatten_metrics(rr))
            log.info("Random/%s NDCG@10=%.4f", split_name,
                     rr.metrics["all"].get("NDCG@10", float("nan")))
        del rec; gc.collect()

    # ---------- M2: MostPopular -------------------------------------------
    if is_active("MostPopular"):
        log.info("== MostPopular ==")
        rec, t_fit = fit_recommender(
            lambda: MostPopularRecommender(ds.n_users, ds.n_items),
            ds.train_csr,
        )
        for split_name, split_csr in splits.items():
            t0 = time.time()
            metrics = evaluate_recommender(
                rec, ds.train_csr, split_csr,
                ds.item_train_count, ds.user_train_count, ks,
                user_batch=args.user_batch,
                light_q=seg_cfg["light_user_quantile"],
                heavy_q=seg_cfg["heavy_user_quantile"],
                cold_item_max=seg_cfg["cold_item_max_train_count"],
            )
            t_eval = time.time() - t0
            rr = RunResult(
                subset=subset, split=split_name, model="MostPopular",
                content_variant="none",
                fit_seconds=t_fit, eval_seconds=t_eval, peak_rss_mb=_peak_rss_mb(),
                metrics={s: b.as_dict() for s, b in metrics.items()},
            )
            rows_all.extend(_flatten_metrics(rr))
            log.info("MostPopular/%s NDCG@10=%.4f", split_name,
                     rr.metrics["all"].get("NDCG@10", float("nan")))
        del rec; gc.collect()

    # ---------- M3: ItemKNN -----------------------------------------------
    if is_active("ItemKNN"):
        log.info("== ItemKNN ==")
        knn_cfg = cfg["models"]["itemknn"]
        rec, t_fit = fit_recommender(
            lambda: ItemKNNRecommender(
                ds.n_users, ds.n_items,
                k_neighbors=knn_cfg["k_neighbors"], shrink=knn_cfg["shrink"],
            ),
            ds.train_csr,
        )
        backbones["ItemKNN"] = rec
        for split_name, split_csr in splits.items():
            t0 = time.time()
            metrics = evaluate_recommender(
                rec, ds.train_csr, split_csr,
                ds.item_train_count, ds.user_train_count, ks,
                user_batch=args.user_batch,
                light_q=seg_cfg["light_user_quantile"],
                heavy_q=seg_cfg["heavy_user_quantile"],
                cold_item_max=seg_cfg["cold_item_max_train_count"],
            )
            t_eval = time.time() - t0
            rr = RunResult(
                subset=subset, split=split_name, model="ItemKNN",
                content_variant="none",
                fit_seconds=t_fit, eval_seconds=t_eval, peak_rss_mb=_peak_rss_mb(),
                metrics={s: b.as_dict() for s, b in metrics.items()},
            )
            rows_all.extend(_flatten_metrics(rr))
            log.info("ItemKNN/%s NDCG@10=%.4f", split_name,
                     rr.metrics["all"].get("NDCG@10", float("nan")))

    # ---------- M4: ContentKNN (per content variant) ----------------------
    if is_active("ContentKNN"):
        log.info("== ContentKNN ==")
        ck_cfg = cfg["models"]["content_knn"]
        for vname, cm in content_variants_knn.items():
            log.info("  ContentKNN/%s  features=%s", vname, cm.dense.shape)
            rec, t_fit = fit_recommender(
                lambda: ContentKNNRecommender(
                    ds.n_users, ds.n_items, k_neighbors=ck_cfg["k_neighbors"],
                ),
                ds.train_csr, item_features=cm.dense,
            )
            contentknn_models[vname] = rec
            contentknn_fit_seconds[vname] = t_fit
            for split_name, split_csr in splits.items():
                t0 = time.time()
                metrics = evaluate_recommender(
                    rec, ds.train_csr, split_csr,
                    ds.item_train_count, ds.user_train_count, ks,
                    user_batch=args.user_batch,
                    light_q=seg_cfg["light_user_quantile"],
                    heavy_q=seg_cfg["heavy_user_quantile"],
                    cold_item_max=seg_cfg["cold_item_max_train_count"],
                )
                t_eval = time.time() - t0
                rr = RunResult(
                    subset=subset, split=split_name, model="ContentKNN",
                    content_variant=vname,
                    fit_seconds=t_fit, eval_seconds=t_eval,
                    peak_rss_mb=_peak_rss_mb(),
                    metrics={s: b.as_dict() for s, b in metrics.items()},
                )
                rows_all.extend(_flatten_metrics(rr))
                log.info("    %s NDCG@10=%.4f", split_name,
                         rr.metrics["all"].get("NDCG@10", float("nan")))

    # ---------- M5: ALS ---------------------------------------------------
    als_rec = None
    if is_active("ALS"):
        log.info("== ALS ==")
        als_cfg = cfg["models"]["als"]
        als_rec, t_fit = fit_recommender(
            lambda: ALSRecommender(
                ds.n_users, ds.n_items,
                factors=als_cfg["factors"],
                regularization=als_cfg["regularization"],
                iterations=als_cfg["iterations"],
                alpha=als_cfg["alpha"],
                seed=seed,
            ),
            ds.train_csr,
            conf_csr=ds.train_conf,
        )
        backbones["ALS"] = als_rec
        for split_name, split_csr in splits.items():
            t0 = time.time()
            metrics = evaluate_recommender(
                als_rec, ds.train_csr, split_csr,
                ds.item_train_count, ds.user_train_count, ks,
                user_batch=args.user_batch,
                light_q=seg_cfg["light_user_quantile"],
                heavy_q=seg_cfg["heavy_user_quantile"],
                cold_item_max=seg_cfg["cold_item_max_train_count"],
            )
            t_eval = time.time() - t0
            rr = RunResult(
                subset=subset, split=split_name, model="ALS",
                content_variant="none",
                fit_seconds=t_fit, eval_seconds=t_eval, peak_rss_mb=_peak_rss_mb(),
                metrics={s: b.as_dict() for s, b in metrics.items()},
            )
            rows_all.extend(_flatten_metrics(rr))
            log.info("ALS/%s NDCG@10=%.4f", split_name,
                     rr.metrics["all"].get("NDCG@10", float("nan")))

    # ---------- M6: BPR ---------------------------------------------------
    if is_active("BPR"):
        log.info("== BPR ==")
        bpr_cfg = cfg["models"]["bpr"]
        rec, t_fit = fit_recommender(
            lambda: BPRRecommender(
                ds.n_users, ds.n_items,
                factors=bpr_cfg["factors"],
                learning_rate=bpr_cfg["learning_rate"],
                regularization=bpr_cfg["regularization"],
                iterations=bpr_cfg["iterations"],
                seed=seed,
            ),
            ds.train_csr,
        )
        backbones["BPR"] = rec
        for split_name, split_csr in splits.items():
            t0 = time.time()
            metrics = evaluate_recommender(
                rec, ds.train_csr, split_csr,
                ds.item_train_count, ds.user_train_count, ks,
                user_batch=args.user_batch,
                light_q=seg_cfg["light_user_quantile"],
                heavy_q=seg_cfg["heavy_user_quantile"],
                cold_item_max=seg_cfg["cold_item_max_train_count"],
            )
            t_eval = time.time() - t0
            rr = RunResult(
                subset=subset, split=split_name, model="BPR",
                content_variant="none",
                fit_seconds=t_fit, eval_seconds=t_eval, peak_rss_mb=_peak_rss_mb(),
                metrics={s: b.as_dict() for s, b in metrics.items()},
            )
            rows_all.extend(_flatten_metrics(rr))
            log.info("BPR/%s NDCG@10=%.4f", split_name,
                     rr.metrics["all"].get("NDCG@10", float("nan")))

    # ---------- M7: Hybrid ALS + ContentKNN -------------------------------
    if is_active("Hybrid") and als_rec is not None:
        log.info("== Hybrid (ALS + ContentKNN, alpha grid) ==")
        alphas = cfg["models"]["hybrid"]["alphas"]
        for vname, ck in contentknn_models.items():
            for alpha in alphas:
                model_name = f"Hybrid(ALS+CKNN,a={alpha})"
                rec = HybridLateFusion(als_rec, ck, alpha=alpha)
                # No fitting required (component models pre-fit).
                for split_name, split_csr in splits.items():
                    t0 = time.time()
                    metrics = evaluate_recommender(
                        rec, ds.train_csr, split_csr,
                        ds.item_train_count, ds.user_train_count, ks,
                        user_batch=args.user_batch,
                        light_q=seg_cfg["light_user_quantile"],
                        heavy_q=seg_cfg["heavy_user_quantile"],
                        cold_item_max=seg_cfg["cold_item_max_train_count"],
                    )
                    t_eval = time.time() - t0
                    rr = RunResult(
                        subset=subset, split=split_name, model=model_name,
                        content_variant=vname,
                        fit_seconds=0.0, eval_seconds=t_eval,
                        peak_rss_mb=_peak_rss_mb(),
                        metrics={s: b.as_dict() for s, b in metrics.items()},
                    )
                    rows_all.extend(_flatten_metrics(rr))
                    log.info("  Hybrid alpha=%.1f / %s / %s NDCG@10=%.4f",
                             alpha, vname, split_name,
                             rr.metrics["all"].get("NDCG@10", float("nan")))

    # ---------- M8: LightFM with each content variant ---------------------
    if is_active("LightFM"):
        log.info("== LightFM (per content variant) ==")
        lf_cfg = cfg["models"]["lightfm"]
        whitelist = set(lf_cfg.get("variant_whitelist") or content_variants_lightfm.keys())
        for vname, cm in content_variants_lightfm.items():
            if vname not in whitelist:
                log.info("  LightFM/%s  -- skipped (not in whitelist)", vname)
                continue
            log.info("  LightFM/%s  feats=%s nnz=%d",
                     vname, cm.sparse.shape, cm.sparse.nnz)
            rec, t_fit = fit_recommender(
                lambda: LightFMRecommender(
                    ds.n_users, ds.n_items,
                    no_components=lf_cfg["no_components"],
                    loss=lf_cfg["loss"],
                    epochs=lf_cfg["epochs"],
                    learning_rate=lf_cfg["learning_rate"],
                    item_alpha=lf_cfg["item_alpha"],
                    user_alpha=lf_cfg["user_alpha"],
                    seed=seed,
                    n_jobs=int(lf_cfg.get("n_jobs", 1)),
                ),
                ds.train_csr,
                item_features=cm.sparse,
            )
            for split_name, split_csr in splits.items():
                t0 = time.time()
                metrics = evaluate_recommender(
                    rec, ds.train_csr, split_csr,
                    ds.item_train_count, ds.user_train_count, ks,
                    user_batch=max(args.user_batch // 4, 32),
                    light_q=seg_cfg["light_user_quantile"],
                    heavy_q=seg_cfg["heavy_user_quantile"],
                    cold_item_max=seg_cfg["cold_item_max_train_count"],
                )
                t_eval = time.time() - t0
                rr = RunResult(
                    subset=subset, split=split_name, model="LightFM",
                    content_variant=vname,
                    fit_seconds=t_fit, eval_seconds=t_eval,
                    peak_rss_mb=_peak_rss_mb(),
                    metrics={s: b.as_dict() for s, b in metrics.items()},
                )
                rows_all.extend(_flatten_metrics(rr))
                log.info("    %s NDCG@10=%.4f", split_name,
                         rr.metrics["all"].get("NDCG@10", float("nan")))
            del rec; gc.collect()

    # ---------- M9: RRF мета-комбинации ---------------------------------
    # Reciprocal Rank Fusion поверх уже обученных моделей. Не требует
    # обучения — только rank-fusion поверх score_users() компонентов.
    if is_active("RRF") and len(backbones) >= 2:
        log.info("== RRF (Reciprocal Rank Fusion) ==")
        # Какие конкретно тройки/пары собираем — выбираем те где есть базовые
        combos = []
        if "ALS" in backbones and "BPR" in backbones:
            combos.append(("RRF(ALS+BPR)", "none",
                           [backbones["ALS"], backbones["BPR"]]))
        # ALS + ContentKNN на разных срезах
        if "ALS" in backbones and contentknn_models:
            for vname in ("C-full64", "C-fine-48", "C-cum16"):
                if vname in contentknn_models:
                    combos.append((f"RRF(ALS+CKNN)", vname,
                                   [backbones["ALS"], contentknn_models[vname]]))
        # Тройной микс
        if ("ALS" in backbones and "BPR" in backbones
                and "C-full64" in contentknn_models):
            combos.append(("RRF(ALS+BPR+CKNN)", "C-full64",
                           [backbones["ALS"], backbones["BPR"],
                            contentknn_models["C-full64"]]))

        for model_name, content_name, components in combos:
            log.info("  %s / %s (k=%d components)", model_name,
                     content_name, len(components))
            rec = RRFRecommender(ds.n_users, ds.n_items,
                                 recommenders=components, k_const=60)
            for split_name, split_csr in splits.items():
                t0 = time.time()
                metrics = evaluate_recommender(
                    rec, ds.train_csr, split_csr,
                    ds.item_train_count, ds.user_train_count, ks,
                    user_batch=args.user_batch,
                    light_q=seg_cfg["light_user_quantile"],
                    heavy_q=seg_cfg["heavy_user_quantile"],
                    cold_item_max=seg_cfg["cold_item_max_train_count"],
                )
                t_eval = time.time() - t0
                rr = RunResult(
                    subset=subset, split=split_name, model=model_name,
                    content_variant=content_name,
                    fit_seconds=0.0, eval_seconds=t_eval,
                    peak_rss_mb=_peak_rss_mb(),
                    metrics={s: b.as_dict() for s, b in metrics.items()},
                )
                rows_all.extend(_flatten_metrics(rr))
                log.info("    %s NDCG@10=%.4f", split_name,
                         rr.metrics["all"].get("NDCG@10", float("nan")))
            del rec; gc.collect()

    out_path = RESULTS_DIR / f"experiments_{subset}.csv"
    _write_csv(rows_all, out_path)
    log.info("Wrote %d rows to %s", len(rows_all), out_path)


if __name__ == "__main__":
    main()
