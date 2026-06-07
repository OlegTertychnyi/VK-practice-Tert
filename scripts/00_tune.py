"""Optuna-тюнинг гиперпараметров ALS и BPR на валидационной NDCG@10.

Использование:
    python scripts/00_tune.py --subset up0.001_ip0.001 --model ALS --n-trials 25
    python scripts/00_tune.py --subset up0.001_ip0.001 --model BPR --n-trials 25
    python scripts/00_tune.py --subset up0.001_ip0.001 --model both --n-trials 25

После прогона лучшие параметры сохраняются в:
    configs/tuned_<subset>.yaml

Этот файл можно подсунуть в 03_train_eval.py через --config.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import optuna  # noqa: E402

from src.config import load_config, make_paths  # noqa: E402
from src.data import load_cached_dataset  # noqa: E402
from src.evaluate import evaluate_recommender  # noqa: E402
from src.models import ALSRecommender, BPRRecommender  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tune")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--subset", default=None)
    p.add_argument("--model", choices=["ALS", "BPR", "both"], default="both")
    p.add_argument("--n-trials", type=int, default=25)
    p.add_argument("--output", default=None,
                   help="Yaml для записи лучших параметров. По умолчанию "
                        "configs/tuned_<subset>.yaml")
    p.add_argument("--timeout", type=int, default=None,
                   help="Жёсткий таймаут на модель в секундах")
    return p.parse_args()


def _eval_ndcg10(rec, ds) -> float:
    """Возвращает NDCG@10 на 'all' сегменте валидационной выборки."""
    metrics = evaluate_recommender(
        recommender=rec,
        train_csr=ds.train_csr,
        eval_csr=ds.val_csr,
        item_train_count=ds.item_train_count,
        user_train_count=ds.user_train_count,
        ks=[10],
        user_batch=256,
        light_q=0.25, heavy_q=0.75, cold_item_max=5,
        extra_segments=False,
    )
    bundle = metrics["all"]
    d = bundle.as_dict() if hasattr(bundle, "as_dict") else bundle
    return float(d.get("NDCG@10", 0.0))


def tune_als(ds, n_trials: int, timeout: int | None, seed: int) -> dict:
    """ALS hyperparams: factors, regularization, iterations, alpha."""
    def objective(trial: optuna.Trial) -> float:
        factors = trial.suggest_categorical("factors", [32, 64, 128, 256])
        regularization = trial.suggest_float("regularization", 5e-4, 2.0, log=True)
        iterations = trial.suggest_categorical("iterations", [10, 15, 20, 30])
        alpha = trial.suggest_float("alpha", 5.0, 200.0, log=True)
        try:
            rec = ALSRecommender(
                n_users=ds.n_users, n_items=ds.n_items,
                factors=factors, regularization=regularization,
                iterations=iterations, alpha=alpha, seed=seed,
            )
            t0 = time.time()
            rec.fit(ds.train_csr, conf_csr=ds.train_conf)
            score = _eval_ndcg10(rec, ds)
            log.info("  ALS trial %d: NDCG@10=%.5f  (f=%d reg=%.4f it=%d a=%.1f, %.1fs)",
                     trial.number, score, factors, regularization,
                     iterations, alpha, time.time() - t0)
            return score
        except Exception as e:
            log.warning("  ALS trial %d FAIL: %s", trial.number, e)
            return 0.0

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler,
                                study_name="ALS")
    study.optimize(objective, n_trials=n_trials, timeout=timeout,
                   show_progress_bar=False)
    log.info("ALS best NDCG@10=%.5f  params=%s", study.best_value, study.best_params)
    return {"best_value": study.best_value, "best_params": study.best_params}


def tune_bpr(ds, n_trials: int, timeout: int | None, seed: int) -> dict:
    """BPR hyperparams: factors, learning_rate, regularization, iterations."""
    def objective(trial: optuna.Trial) -> float:
        factors = trial.suggest_categorical("factors", [32, 64, 128, 256])
        learning_rate = trial.suggest_float("learning_rate", 5e-4, 0.5, log=True)
        regularization = trial.suggest_float("regularization", 1e-5, 0.2, log=True)
        iterations = trial.suggest_categorical("iterations", [20, 50, 100, 150])
        try:
            rec = BPRRecommender(
                n_users=ds.n_users, n_items=ds.n_items,
                factors=factors, learning_rate=learning_rate,
                regularization=regularization, iterations=iterations, seed=seed,
            )
            t0 = time.time()
            rec.fit(ds.train_csr)
            score = _eval_ndcg10(rec, ds)
            log.info("  BPR trial %d: NDCG@10=%.5f  (f=%d lr=%.4f reg=%.4f it=%d, %.1fs)",
                     trial.number, score, factors, learning_rate,
                     regularization, iterations, time.time() - t0)
            return score
        except Exception as e:
            log.warning("  BPR trial %d FAIL: %s", trial.number, e)
            return 0.0

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler,
                                study_name="BPR")
    study.optimize(objective, n_trials=n_trials, timeout=timeout,
                   show_progress_bar=False)
    log.info("BPR best NDCG@10=%.5f  params=%s", study.best_value, study.best_params)
    return {"best_value": study.best_value, "best_params": study.best_params}


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    subset = args.subset or cfg["data"]["subset"]
    paths = make_paths(subset, local_dir=cfg["data"]["local_dir"])
    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)

    log.info("Loading cached dataset from %s", paths.cache_dir)
    ds = load_cached_dataset(paths.cache_dir)
    log.info("n_users=%d  n_items=%d  train_nnz=%d  val_nnz=%d",
             ds.n_users, ds.n_items, ds.train_csr.nnz, ds.val_csr.nnz)

    output = Path(args.output) if args.output else Path(
        f"configs/tuned_{subset}.yaml")
    output.parent.mkdir(parents=True, exist_ok=True)

    # Загружаем существующий tuned-файл если есть (чтобы дописать вторую модель)
    tuned_cfg = {}
    if output.exists():
        with open(output) as f:
            tuned_cfg = yaml.safe_load(f) or {}

    # Базовая структура: копируем default + накатим обновления
    base = yaml.safe_load(Path(args.config or "configs/default.yaml").read_text())
    for key in ("seed", "data", "eval", "content_variants"):
        tuned_cfg.setdefault(key, base[key])
    tuned_cfg.setdefault("models", base["models"].copy())

    if args.model in ("ALS", "both"):
        log.info("===== Tuning ALS, n_trials=%d =====", args.n_trials)
        t0 = time.time()
        res = tune_als(ds, args.n_trials, args.timeout, seed)
        log.info("ALS tuning done in %.0fs", time.time() - t0)
        tuned_cfg["models"]["als"] = res["best_params"]
        tuned_cfg["models"]["als"]["_tuned_ndcg10"] = round(res["best_value"], 6)

    if args.model in ("BPR", "both"):
        log.info("===== Tuning BPR, n_trials=%d =====", args.n_trials)
        t0 = time.time()
        res = tune_bpr(ds, args.n_trials, args.timeout, seed)
        log.info("BPR tuning done in %.0fs", time.time() - t0)
        tuned_cfg["models"]["bpr"] = res["best_params"]
        tuned_cfg["models"]["bpr"]["_tuned_ndcg10"] = round(res["best_value"], 6)

    with open(output, "w") as f:
        yaml.safe_dump(tuned_cfg, f, allow_unicode=True, sort_keys=False)
    log.info("Saved tuned config: %s", output)


if __name__ == "__main__":
    main()
