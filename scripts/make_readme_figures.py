"""Render the README summary figures from committed result tables.

Usage: python scripts/make_readme_figures.py
Writes docs/assets/retrieval_recall20.png and docs/assets/ranking_ablation.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
OUT = ROOT / "docs" / "assets"

GREY = "#B8BEC6"
ACCENT = "#2E6FD8"
INK = "#1F2328"

LABELS = {
    "popularity": "Popularity",
    "itemcf": "ItemCF",
    "mf": "MF-BPR",
    "sasrec": "SASRec",
    "lightgcn": "LightGCN",
    "spatial_lightgcn": "Spatial-LightGCN (ours)",
}


def _style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.tick_params(axis="x", colors="#57606A")
    ax.xaxis.grid(True, color="#EAEEF2")
    ax.set_axisbelow(True)


def retrieval_figure():
    df = pd.read_csv(RESULTS / "summary.csv")
    df = df[df["model"].isin(LABELS)].sort_values("recall@20")
    names = [LABELS[m] for m in df["model"]]
    colors = [ACCENT if m == "spatial_lightgcn" else GREY for m in df["model"]]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    bars = ax.barh(names, df["recall@20"], color=colors, height=0.6)
    for bar, value in zip(bars, df["recall@20"]):
        ax.text(value + 0.003, bar.get_y() + bar.get_height() / 2, f"{value:.3f}",
                va="center", fontsize=9, color=INK)
    ax.set_xlabel("Recall@20 on Gowalla (full ranking)", color="#57606A")
    ax.set_title("Retrieval: adding POI-POI spatial edges lifts LightGCN by 3.45%",
                 loc="left", fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "retrieval_recall20.png")


def ranking_figure():
    df = pd.read_csv(RESULTS / "ranking_eval.csv", keep_default_na=False)
    steps = [
        ("retrieval_score_sort", "n/a", "Retrieval score only"),
        ("ranker_gbdt_ablation", "stats", "+ user/item statistics"),
        ("ranker_gbdt_ablation", "spatial", "+ spatial features"),
        ("ranker_gbdt", "full", "+ cross & context (24 features)"),
    ]
    values, names = [], []
    for method, group, label in steps:
        row = df[(df["method"] == method) & (df["feature_group"] == group)].iloc[0]
        values.append(row["recall@20"])
        names.append(label)
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
    colors = [GREY] * (len(values) - 1) + [ACCENT]
    bars = ax.barh(names[::-1], values[::-1], color=colors[::-1], height=0.6)
    for bar, value in zip(bars, values[::-1]):
        ax.text(value + 0.005, bar.get_y() + bar.get_height() / 2, f"{value:.3f}",
                va="center", fontsize=9, color=INK)
    ax.set_xlabel("Recall@20 within the Spatial-LightGCN top-200 candidate pool", color="#57606A")
    ax.set_title("Ranking: GBDT feature groups take Recall@20 from 0.41 to 0.58",
                 loc="left", fontsize=11, color=INK)
    ax.set_xlim(0, 0.68)
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "ranking_ablation.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    retrieval_figure()
    ranking_figure()
