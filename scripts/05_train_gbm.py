"""Двухэтапная рекомендательная система: ALS-кандидаты → XGBoost LambdaMART.

Этап 1 (генератор): ALS (с подобранными гиперпараметрами) формирует top-N
кандидатов на пользователя.
Этап 2 (ранжировщик): XGBoost с objective=rank:ndcg (LambdaMART) переранжирует
кандидатов по признакам, объединяющим коллаборативные скоры, их ранги,
контентную близость и популярность.

Отличие от типового binary-classification реранкера: задача обучения —
ранжирование (LambdaMART), а не классификация; в признаки добавлены ранги
(перекликается с RRF-ансамблем).

Запуск:
    python scripts/05_train_gbm.py --subset up0.001_ip0.001 --config configs/tuned_up0.001_ip0.001.yaml
    python scripts/05_train_gbm.py --subset ur0.01_ir0.01 --config configs/tuned_ur0.01_ir0.01.yaml

Дописывает строки (model='GBM2stage') в results/experiments_<subset>.csv.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import xgboost as xgb  # noqa: E402

from src.config import load_config, make_paths, RESULTS_DIR  # noqa: E402
from src.data import load_cached_dataset  # noqa: E402
from src.metrics import compute_all  # noqa: E402
from src.models import ALSRecommender, BPRRecommender  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("gbm2stage")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--subset", default=None)
    p.add_argument("--cand-n", type=int, default=200,
                   help="Сколько ALS-кандидатов на пользователя.")
    p.add_argument("--n-estimators", type=int, default=200)
    p.add_argument("--max-depth", type=int, default=6)
    p.add_argument("--learning-rate", type=float, default=0.1)
    p.add_argument("--user-batch", type=int, default=512)
    return p.parse_args()


def build_user_profiles(train_csr: csr_matrix, item_emb: np.ndarray) -> np.ndarray:
    """Контентный профиль пользователя = среднее L2-нормированных эмбеддингов
    просмотренных айтемов, затем снова L2-нормируем."""
    # train_csr: [n_users, n_items] (бинарный), item_emb: [n_items, d] (L2-norm)
    prof = train_csr.astype(np.float32) @ item_emb  # [n_users, d]
    cnt = np.asarray(train_csr.sum(axis=1)).ravel().astype(np.float32)
    cnt = np.maximum(cnt, 1.0)
    prof /= cnt[:, None]
    norms = np.linalg.norm(prof, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-9)
    return (prof / norms).astype(np.float32)


def candidates_and_features(
    users: np.ndarray,
    als: ALSRecommender,
    bpr: BPRRecommender,
    item_emb: np.ndarray,
    user_prof: np.ndarray,
    item_pop_log: np.ndarray,
    user_hist_log: np.ndarray,
    train_csr: csr_matrix,
    cand_n: int,
    user_batch: int,
    mask_train: bool,
):
    """Возвращает для каждого пользователя: матрицу кандидатов [U, cand_n] и
    признаки [U*cand_n, F]. Признаки:
        0 als_score, 1 bpr_score, 2 als_rank, 3 bpr_rank,
        4 content_cos, 5 item_pop_log, 6 user_hist_log
    """
    U = users.size
    cand = np.zeros((U, cand_n), dtype=np.int64)
    feats = np.zeros((U * cand_n, 7), dtype=np.float32)

    train_csr = train_csr.tocsr()
    for start in range(0, U, user_batch):
        bu = users[start:start + user_batch]
        als_scores = als.score_users(bu)            # [b, n_items]
        bpr_scores = bpr.score_users(bu)            # [b, n_items]

        if mask_train:
            for i, u in enumerate(bu):
                s, e = train_csr.indptr[u], train_csr.indptr[u + 1]
                als_scores[i, train_csr.indices[s:e]] = -np.inf

        # top-N кандидатов по ALS
        top = np.argpartition(-als_scores, kth=cand_n - 1, axis=1)[:, :cand_n]
        for i in range(bu.size):
            u = bu[i]
            ci = top[i]
            # упорядочим кандидатов по убыванию ALS-скора
            order = np.argsort(-als_scores[i, ci])
            ci = ci[order]
            gi = start + i
            cand[gi] = ci

            a = als_scores[i, ci]
            b = bpr_scores[i, ci]
            # ранги внутри множества кандидатов (0 = лучший)
            a_rank = np.argsort(np.argsort(-a)).astype(np.float32)
            b_rank = np.argsort(np.argsort(-b)).astype(np.float32)
            ccos = item_emb[ci] @ user_prof[u]      # [cand_n]

            row0 = gi * cand_n
            feats[row0:row0 + cand_n, 0] = a
            feats[row0:row0 + cand_n, 1] = b
            feats[row0:row0 + cand_n, 2] = a_rank
            feats[row0:row0 + cand_n, 3] = b_rank
            feats[row0:row0 + cand_n, 4] = ccos
            feats[row0:row0 + cand_n, 5] = item_pop_log[ci]
            feats[row0:row0 + cand_n, 6] = user_hist_log[u]
    return cand, feats


def labels_from_relevant(users, cand, relevant_sets):
    """y[u*cand_n + j] = 1 если cand[u,j] входит в relevant_sets[user]."""
    U, cn = cand.shape
    y = np.zeros(U * cn, dtype=np.int32)
    for i, u in enumerate(users):
        rel = relevant_sets[u]
        if not rel:
            continue
        row = cand[i]
        base = i * cn
        for j in range(cn):
            if int(row[j]) in rel:
                y[base + j] = 1
    return y


def predict_topk(model, cand, feats, cand_n, K=100):
    """Возвращает [U, K] переранжированных айтемов по скору XGBoost."""
    dmat = xgb.DMatrix(feats)
    scores = model.predict(dmat)  # [U*cand_n]
    U = cand.shape[0]
    scores = scores.reshape(U, cand_n)
    order = np.argsort(-scores, axis=1)[:, :K]
    rows = np.arange(U)[:, None]
    return cand[rows, order]


def eval_segment(pred_items, relevant_sets, eval_users, seg_users,
                 n_items, item_train_count):
    """Метрики для подмножества пользователей seg_users (индексы в eval_users)."""
    mask = np.isin(eval_users, seg_users)
    if mask.sum() == 0:
        return None
    sub_pred = pred_items[mask]
    sub_rel = [relevant_sets[u] for u in eval_users[mask]]
    return compute_all(sub_pred, sub_rel, n_items, item_train_count, ks=[10, 20, 50, 100])


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    subset = args.subset or cfg["data"]["subset"]
    paths = make_paths(subset, local_dir=cfg["data"]["local_dir"])
    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)

    log.info("Loading cached dataset from %s", paths.cache_dir)
    ds = load_cached_dataset(paths.cache_dir)
    log.info("n_users=%d n_items=%d", ds.n_users, ds.n_items)

    # Эмбеддинги: L2-нормируем
    emb = np.ascontiguousarray(ds.item_embeddings, dtype=np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)

    item_pop_log = np.log1p(ds.item_train_count.astype(np.float32))
    user_hist_log = np.log1p(ds.user_train_count.astype(np.float32))
    user_prof = build_user_profiles(ds.train_csr, emb)

    # ── Этап 1: фитим ALS + BPR с подобранными гиперпараметрами ─────────────
    als_cfg = cfg["models"]["als"]
    bpr_cfg = cfg["models"]["bpr"]
    log.info("Fitting ALS (factors=%s)...", als_cfg["factors"])
    als = ALSRecommender(ds.n_users, ds.n_items,
                         factors=als_cfg["factors"],
                         regularization=als_cfg["regularization"],
                         iterations=als_cfg["iterations"],
                         alpha=als_cfg["alpha"], seed=seed)
    als.fit(ds.train_csr, conf_csr=ds.train_conf)

    log.info("Fitting BPR (factors=%s)...", bpr_cfg["factors"])
    bpr = BPRRecommender(ds.n_users, ds.n_items,
                         factors=bpr_cfg["factors"],
                         learning_rate=bpr_cfg["learning_rate"],
                         regularization=bpr_cfg["regularization"],
                         iterations=bpr_cfg["iterations"], seed=seed)
    bpr.fit(ds.train_csr)

    # ── Целевые множества ───────────────────────────────────────────────────
    def relevant(eval_csr):
        eval_csr = eval_csr.tocsr()
        return [set(int(i) for i in eval_csr.indices[eval_csr.indptr[u]:eval_csr.indptr[u + 1]])
                for u in range(eval_csr.shape[0])]

    rel_val = relevant(ds.val_csr)
    rel_test = relevant(ds.test_csr)
    val_users = np.array([u for u, s in enumerate(rel_val) if s], dtype=np.int64)
    test_users = np.array([u for u, s in enumerate(rel_test) if s], dtype=np.int64)
    log.info("val_users=%d test_users=%d", val_users.size, test_users.size)

    # ── Признаки для train (val-метки) ──────────────────────────────────────
    t0 = time.time()
    log.info("Building candidates+features for VAL (train of ranker)...")
    cand_val, feats_val = candidates_and_features(
        val_users, als, bpr, emb, user_prof, item_pop_log, user_hist_log,
        ds.train_csr, args.cand_n, args.user_batch, mask_train=True)
    y_val = labels_from_relevant(val_users, cand_val, rel_val)
    group_val = np.full(val_users.size, args.cand_n, dtype=np.int64)

    # ── Обучение XGBoost LambdaMART ─────────────────────────────────────────
    log.info("Training XGBoost LambdaMART (rank:ndcg)...")
    dtrain = xgb.DMatrix(feats_val, label=y_val)
    dtrain.set_group(group_val)
    params = {
        "objective": "rank:ndcg",
        "eval_metric": "ndcg@10",
        "eta": args.learning_rate,
        "max_depth": args.max_depth,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": seed,
    }
    model = xgb.train(params, dtrain, num_boost_round=args.n_estimators)
    fit_seconds = time.time() - t0

    feat_names = ["als", "bpr", "als_rank", "bpr_rank", "content_cos",
                  "item_pop", "user_hist"]
    importances = model.get_score(importance_type="gain")
    log.info("Feature importance (gain): %s",
             {feat_names[int(k[1:])]: round(v, 1) for k, v in importances.items()})

    # ── Оценка на TEST ──────────────────────────────────────────────────────
    log.info("Building candidates+features for TEST...")
    cand_test, feats_test = candidates_and_features(
        test_users, als, bpr, emb, user_prof, item_pop_log, user_hist_log,
        ds.train_csr, args.cand_n, args.user_batch, mask_train=True)
    t_eval0 = time.time()
    pred_test = predict_topk(model, cand_test, feats_test, args.cand_n, K=100)
    eval_seconds = time.time() - t_eval0

    # Сегменты пользователей
    uc = ds.user_train_count
    q25, q75 = np.quantile(uc[uc > 0], [0.25, 0.75])
    light = np.where(uc <= q25)[0]
    heavy = np.where(uc >= q75)[0]
    medium = np.where((uc > q25) & (uc < q75))[0]

    segments = {
        "all": test_users,
        "light_users": light,
        "medium_users": medium,
        "heavy_users": heavy,
    }

    rows = []
    for seg_name, seg_users in segments.items():
        bundle = eval_segment(pred_test, rel_test, test_users, seg_users,
                              ds.n_items, ds.item_train_count)
        if bundle is None:
            continue
        row = {
            "subset": subset, "split": "test", "model": "GBM2stage",
            "content_variant": "ALS+BPR+content", "segment": seg_name,
            "fit_seconds": round(fit_seconds, 3),
            "eval_seconds": round(eval_seconds, 3),
            "peak_rss_mb": 0.0,
        }
        for k, v in bundle.as_dict().items():
            row[k] = round(float(v), 6)
        rows.append(row)
        log.info("  %s NDCG@10=%.5f", seg_name,
                 bundle.as_dict().get("NDCG@10", float("nan")))

    # ── Дописываем в общий CSV ──────────────────────────────────────────────
    out_path = RESULTS_DIR / f"experiments_{subset}.csv"
    existing = []
    header = None
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            r = csv.DictReader(f)
            header = r.fieldnames
            existing = list(r)

    # Удаляем старые GBM2stage строки (идемпотентность)
    existing = [e for e in existing if e.get("model") != "GBM2stage"]

    all_keys = []
    seen = set()
    for r in (existing + rows):
        for k in r.keys():
            if k not in seen:
                seen.add(k); all_keys.append(k)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        for r in existing + rows:
            w.writerow({k: r.get(k, "") for k in all_keys})
    log.info("Appended %d GBM2stage rows to %s", len(rows), out_path)


if __name__ == "__main__":
    main()
