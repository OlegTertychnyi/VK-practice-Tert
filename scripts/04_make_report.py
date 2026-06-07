"""Generate plots and the final markdown report from experiments_*.csv."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS_DIR, REPORTS_DIR, PLOTS_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("report")

PRIMARY_METRIC = "NDCG@10"
SECONDARY_METRICS = ["Recall@10", "MAP@10", "HitRate@10", "Coverage@10", "Novelty@10"]


def _load_runs(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    log.info("Loaded %d rows from %s", len(df), csv_path)
    return df


def _prep(df: pd.DataFrame, split: str = "test", segment: str = "all") -> pd.DataFrame:
    out = df[(df["split"] == split) & (df["segment"] == segment)].copy()
    out["display"] = out.apply(
        lambda r: r["model"] if r["content_variant"] == "none" else f"{r['model']}/{r['content_variant']}",
        axis=1,
    )
    return out


def plot_model_bar(df: pd.DataFrame, metric: str, title: str, out_path: Path) -> None:
    """Bar chart of best (model, content_variant) per model on a metric."""
    if df.empty or metric not in df.columns:
        log.warning("Skipping %s: metric=%s not found", out_path.name, metric)
        return
    best = (
        df.sort_values(metric, ascending=False)
        .groupby("model", as_index=False)
        .first()
        .sort_values(metric, ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(best["display"], best[metric], color="#3b82f6")
    for b, v in zip(bars, best[metric]):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.4f}", va="center", fontsize=9)
    ax.set_xlabel(metric)
    ax.set_title(title)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    log.info("wrote %s", out_path)


def plot_semantic_curve(df: pd.DataFrame, metric: str, out_path: Path,
                        model: str = "ContentKNN") -> None:
    """Quality vs cumulative semantic dim (Matryoshka cumulative slices)."""
    order = ["none", "C-coarse-4", "C-cum16", "C-cum32", "C-full64"]
    dims = {"none": 0, "C-coarse-4": 4, "C-cum16": 16, "C-cum32": 32, "C-full64": 64}
    sub = df[(df["model"] == model) & (df["content_variant"].isin(order))].copy()
    if sub.empty:
        return
    sub["dim"] = sub["content_variant"].map(dims)
    sub = sub.sort_values("dim")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sub["dim"], sub[metric], marker="o", linewidth=2, color="#10b981")
    for x, y, lbl in zip(sub["dim"], sub[metric], sub["content_variant"]):
        ax.annotate(f"{lbl}\n{y:.4f}", (x, y), textcoords="offset points",
                    xytext=(5, 8), fontsize=8)
    ax.set_xlabel("Cumulative semantic dimensionality (Matryoshka)")
    ax.set_ylabel(metric)
    ax.set_title(f"{model}: {metric} vs cumulative content dim")
    ax.grid(linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    log.info("wrote %s", out_path)


def plot_granularity(df: pd.DataFrame, metric: str, out_path: Path,
                     model: str = "ContentKNN") -> None:
    """Coarse vs Mid vs Fine semantic slice (same model, different slice)."""
    sub = df[(df["model"] == model) &
             (df["content_variant"].isin(["C-coarse-4", "C-mid-12", "C-fine-48"]))].copy()
    if sub.empty:
        return
    order = ["C-coarse-4", "C-mid-12", "C-fine-48"]
    sub = sub.set_index("content_variant").loc[[o for o in order if o in sub["content_variant"].values]].reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(sub["content_variant"], sub[metric],
                  color=["#3b82f6", "#f59e0b", "#ef4444"])
    for b, v in zip(bars, sub[metric]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel(metric)
    ax.set_title(f"{model}: semantic granularity (coarse / mid / fine, equal-rank)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    log.info("wrote %s", out_path)


def plot_lightfm_signal_types(df: pd.DataFrame, metric: str, out_path: Path) -> None:
    """LightFM: pure CF / semantic / author / format / combo as different types of content."""
    label_map = {
        "none": "no content (CF only)",
        "C-coarse-4": "semantic (coarse 4-dim)",
        "F-author": "author one-hot",
        "F-format": "format (duration buckets)",
        "F-combo": "semantic-4 + author + format",
    }
    sub = df[(df["model"] == "LightFM") &
             (df["content_variant"].isin(label_map.keys()))].copy()
    if sub.empty:
        return
    sub["label"] = sub["content_variant"].map(label_map)
    sub = sub.sort_values(metric)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(sub["label"], sub[metric], color="#7c3aed")
    for b, v in zip(bars, sub[metric]):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.4f}", va="center", fontsize=9)
    ax.set_xlabel(metric)
    ax.set_title("LightFM: content signal type comparison")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    log.info("wrote %s", out_path)


def plot_hybrid_alpha(df: pd.DataFrame, metric: str, out_path: Path) -> None:
    """Hybrid late-fusion alpha sweep (alpha=0: ContentKNN, alpha=1: ALS)."""
    sub = df[df["model"].str.startswith("Hybrid")].copy()
    if sub.empty:
        return
    sub["alpha"] = sub["model"].str.extract(r"a=([\d.]+)").astype(float)
    fig, ax = plt.subplots(figsize=(9, 5))
    for variant in sorted(sub["content_variant"].unique()):
        s = sub[sub["content_variant"] == variant].sort_values("alpha")
        ax.plot(s["alpha"], s[metric], marker="o", linewidth=1.5, label=variant)
    ax.set_xlabel(r"$\alpha$  (0 = ContentKNN, 1 = ALS)")
    ax.set_ylabel(metric)
    ax.set_title("Hybrid late-fusion: ALS + ContentKNN by content variant")
    ax.grid(linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    log.info("wrote %s", out_path)


def plot_segments(df_all: pd.DataFrame, metric: str, out_path: Path) -> None:
    """Heatmap-style: rows = best models, cols = segments."""
    pivot = (df_all
             .pivot_table(index=["model", "content_variant"], columns="segment", values=metric, aggfunc="max")
             .dropna(how="all"))
    if pivot.empty:
        return
    # Sort by 'all' segment desc, top 12 rows.
    if "all" in pivot.columns:
        pivot = pivot.sort_values("all", ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels([f"{m}/{c}" for m, c in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        color="white" if v < pivot.values[~np.isnan(pivot.values)].mean() else "black",
                        fontsize=8)
    fig.colorbar(im, ax=ax, label=metric)
    ax.set_title(f"{metric} across segments (top-12 by all-segment)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    log.info("wrote %s", out_path)


def _df_to_md(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    """Render a DataFrame as a GitHub-flavored markdown table.

    Reset index first so the index becomes a real column. Numeric columns are
    formatted with ``float_fmt``; everything else stringified verbatim.
    """
    df = df.copy()
    if not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index()
    cols = list(df.columns)
    rows: list[list[str]] = []
    for _, r in df.iterrows():
        row: list[str] = []
        for c in cols:
            v = r[c]
            if isinstance(v, (int, np.integer)):
                row.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                row.append(format(float(v), float_fmt))
            else:
                row.append(str(v))
        rows.append(row)
    out = ["| " + " | ".join(map(str, cols)) + " |",
           "| " + " | ".join(["---"] * len(cols)) + " |"]
    out.extend("| " + " | ".join(r) + " |" for r in rows)
    return "\n".join(out)


def make_markdown(
    df_all: pd.DataFrame,
    df_test: pd.DataFrame,
    subset: str,
    out_path: Path,
    plots: dict[str, str],
) -> None:
    lines = []
    add = lines.append

    add("# VK-LSVD: влияние контентных эмбеддингов на качество рекомендаций")
    add("")
    add(f"Подвыборка: **{subset}**. Метрика отбора: **{PRIMARY_METRIC}** на тесте.")
    add("")
    add("## Постановка")
    add("")
    add("Сравниваем коллаборативные модели и их гибридные расширения с разными "
        "видами контентных сигналов. Поскольку VK-LSVD предоставляет один "
        "production-эмбеддинг (мультимодальный, 64-dim, упорядоченные компоненты), "
        "мы трактуем «разные виды контентных эмбеддингов» через две оси:")
    add("")
    add("- **семантическая гранулярность** (Matryoshka-срезы 64-dim вектора): "
        "`coarse [0:4]`, `mid [4:16]`, `fine [16:64]`, кумулятивные `[:16]`, `[:32]`, `[:64]`;")
    add("- **тип контентного признака**: семантический эмбеддинг, авторский one-hot "
        "(`author_id`), форматный (`duration` buckets), и их комбинация.")
    add("")
    add("Подробное описание в `PLAN.md`.")
    add("")

    # ---- Таблица: best per model on test/all ----
    df = df_test[df_test["segment"] == "all"].copy()
    if not df.empty and PRIMARY_METRIC in df.columns:
        best = (df.sort_values(PRIMARY_METRIC, ascending=False)
                  .groupby("model", as_index=False)
                  .first())
        best = best.sort_values(PRIMARY_METRIC, ascending=False)
        cols = ["model", "content_variant", PRIMARY_METRIC, "Recall@10",
                "MAP@10", "HitRate@10", "Coverage@10", "Novelty@10",
                "fit_seconds", "eval_seconds"]
        keep = [c for c in cols if c in best.columns]
        add("## Сводка: лучшая конфигурация на каждую модель (test, segment=all)")
        add("")
        add(_df_to_md(best[keep]))
        add("")

    # ---- Plots ----
    for title, fname in plots.items():
        add(f"### {title}")
        add("")
        add(f"![{title}](../results/plots/{fname})")
        add("")

    # ---- Robustness ----
    add("## Срезы устойчивости")
    add("")
    seg_metric = PRIMARY_METRIC
    seg_pivot = (df_test
                 .pivot_table(index=["model", "content_variant"], columns="segment",
                              values=seg_metric, aggfunc="max")
                 .dropna(how="all")
                 .sort_values("all", ascending=False)
                 .head(10))
    if not seg_pivot.empty:
        add("Top-10 конфигураций по `all`. Колонки — сегменты пользователей и cold-items.")
        add("")
        add(_df_to_md(seg_pivot.round(4)))
        add("")

    add("## Выводы")
    add("")
    add("См. подробный анализ в `reports/notes.md` (или ниже после ручной интерпретации).")
    add("")
    add("Ключевые тезисы (автоматически):")
    add("")
    if not df.empty:
        top = df.sort_values(PRIMARY_METRIC, ascending=False).head(1).iloc[0]
        add(f"- лучший прогон: **{top['model']} / {top['content_variant']}** "
            f"({PRIMARY_METRIC}={top[PRIMARY_METRIC]:.4f}, "
            f"fit={top.get('fit_seconds', 0):.1f}s).")
        cf_only = df[df["content_variant"] == "none"]
        if not cf_only.empty:
            best_cf = cf_only.sort_values(PRIMARY_METRIC, ascending=False).iloc[0]
            add(f"- лучший чистый CF: **{best_cf['model']}** "
                f"({PRIMARY_METRIC}={best_cf[PRIMARY_METRIC]:.4f}).")
        with_content = df[df["content_variant"] != "none"]
        if not with_content.empty:
            best_c = with_content.sort_values(PRIMARY_METRIC, ascending=False).iloc[0]
            add(f"- лучший контентный/гибридный: **{best_c['model']} / {best_c['content_variant']}** "
                f"({PRIMARY_METRIC}={best_c[PRIMARY_METRIC]:.4f}).")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Report written to %s", out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--subset", default="up0.001_ip0.001")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = RESULTS_DIR / f"experiments_{args.subset}.csv"
    if not csv_path.exists():
        log.error("Results file %s not found. Run scripts/03_train_eval.py first.", csv_path)
        sys.exit(1)
    df = _load_runs(csv_path)

    df_val = _prep(df, split="val", segment="all")
    df_test_all = _prep(df, split="test", segment="all")
    df_test = df[df["split"] == "test"].copy()

    plots: dict[str, str] = {}

    out = PLOTS_DIR / f"{args.subset}_models_bar.png"
    plot_model_bar(df_test_all, PRIMARY_METRIC,
                   f"Best per-model {PRIMARY_METRIC} (test, segment=all)",
                   out)
    plots["Сравнение моделей (best per model)"] = out.name

    out = PLOTS_DIR / f"{args.subset}_semantic_curve_test.png"
    plot_semantic_curve(df_test_all, PRIMARY_METRIC, out, model="ContentKNN")
    plots["ContentKNN: качество vs кумулятивная семантическая размерность (test)"] = out.name

    df_val_all = _prep(df, split="val", segment="all")
    out = PLOTS_DIR / f"{args.subset}_semantic_curve_val.png"
    plot_semantic_curve(df_val_all, PRIMARY_METRIC, out, model="ContentKNN")
    plots["ContentKNN: качество vs кумулятивная семантическая размерность (val)"] = out.name

    out = PLOTS_DIR / f"{args.subset}_granularity_test.png"
    plot_granularity(df_test_all, PRIMARY_METRIC, out, model="ContentKNN")
    plots["ContentKNN: гранулярность сигнала (coarse 4 / mid 12 / fine 48)"] = out.name

    out = PLOTS_DIR / f"{args.subset}_lightfm_signals.png"
    plot_lightfm_signal_types(df_test_all, PRIMARY_METRIC, out)
    plots["LightFM: типы контентных сигналов (semantic / author / format / combo)"] = out.name

    out = PLOTS_DIR / f"{args.subset}_hybrid_alpha.png"
    plot_hybrid_alpha(df_test_all, PRIMARY_METRIC, out)
    plots["Hybrid late-fusion: alpha sweep"] = out.name

    out = PLOTS_DIR / f"{args.subset}_segments.png"
    plot_segments(df_test, PRIMARY_METRIC, out)
    plots["Срезы устойчивости (heatmap)"] = out.name

    make_markdown(df, df_test, args.subset,
                  REPORTS_DIR / f"final_report_{args.subset}.md", plots)


if __name__ == "__main__":
    main()
