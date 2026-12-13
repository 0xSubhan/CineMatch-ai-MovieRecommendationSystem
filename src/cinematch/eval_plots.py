"""Report figures for Phase 6 model evaluation and ablation studies."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from cinematch import config

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10})


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_split_timeline(ratings: pd.DataFrame, figures_dir: Path = config.FIGURES_DIR) -> None:
    """Plot ratings over time with 80/10/10 train/validation/test boundaries."""
    ordered = ratings.sort_values("timestamp").reset_index(drop=True)
    dates = pd.to_datetime(ordered["timestamp"], unit="s")
    n = len(ordered)
    t_val = dates.iloc[int(0.80 * n)]
    t_test = dates.iloc[int(0.90 * n)]

    monthly = pd.DataFrame({"date": dates}).set_index("date").assign(count=1).resample("ME").sum()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(monthly.index, monthly["count"], color="#4C72B0", linewidth=1.6)
    ax.axvline(t_val, color="#DD8452", linestyle="--", linewidth=1.8, label="Val start (80%)")
    ax.axvline(t_test, color="#C44E52", linestyle="--", linewidth=1.8, label="Test start (90%)")
    ax.set_title("Chronological Split Timeline (Ratings per Month)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Ratings / Month")
    ax.legend()
    _save(fig, figures_dir / "fig08_split_timeline.png")


def plot_alpha_curve(curve_df: pd.DataFrame, best_alpha: float, figures_dir: Path = config.FIGURES_DIR) -> None:
    """Plot validation NDCG@10 and RMSE across hybrid alpha values."""
    fig, ax1 = plt.subplots(figsize=(7.2, 4.3))
    ax1.plot(curve_df["alpha"], curve_df["NDCG@10"], marker="o", color="#4C72B0", label="NDCG@10")
    ax1.axvline(best_alpha, color="#55A868", linestyle="--", label=f"Best alpha = {best_alpha}")
    ax1.set_xlabel("Hybrid Weight alpha (0 = SVD, 1 = Content)")
    ax1.set_ylabel("NDCG@10 (Validation)", color="#4C72B0")

    ax2 = ax1.twinx()
    ax2.plot(curve_df["alpha"], curve_df["RMSE"], marker="s", linestyle=":", color="#C44E52", label="RMSE")
    ax2.set_ylabel("RMSE (Validation)", color="#C44E52")
    ax1.set_title("Hybrid Alpha Tuning Curve (Validation Split)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    _save(fig, figures_dir / "fig09_alpha_curve.png")


def plot_model_comparisons(comp_df: pd.DataFrame, figures_dir: Path = config.FIGURES_DIR) -> None:
    """Generate fig10 (RMSE/MAE), fig11 (ranking@10), fig12 (NDCG@K), fig15 (popularity bias)."""
    # fig10: RMSE & MAE
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    x = np.arange(len(comp_df))
    w = 0.35
    ax.bar(x - w / 2, comp_df["RMSE"], w, label="RMSE", color="#4C72B0")
    ax.bar(x + w / 2, comp_df["MAE"], w, label="MAE", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["Model"], rotation=15)
    ax.set_title("Rating Prediction Error by Model (Test Split)")
    ax.set_ylabel("Error (lower is better)")
    ax.legend()
    _save(fig, figures_dir / "fig10_model_comparison_rmse_mae.png")

    # fig11: P@10, R@10, NDCG@10
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.25
    ax.bar(x - w, comp_df["P@10"], w, label="Precision@10", color="#4C72B0")
    ax.bar(x, comp_df["R@10"], w, label="Recall@10", color="#55A868")
    ax.bar(x + w, comp_df["NDCG@10"], w, label="NDCG@10", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["Model"], rotation=15)
    ax.set_title("Top-10 Ranking Metrics by Model (Test Split)")
    ax.set_ylabel("Score (higher is better)")
    ax.legend()
    _save(fig, figures_dir / "fig11_model_comparison_ranking.png")

    # fig12: NDCG@K across K=5,10,20
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ks = [5, 10, 20]
    for _, row in comp_df.iterrows():
        ax.plot(ks, [row["NDCG@5"], row["NDCG@10"], row["NDCG@20"]], marker="o", label=row["Model"])
    ax.set_xticks(ks)
    ax.set_title("NDCG@K across Cutoff K (Test Split)")
    ax.set_xlabel("Cutoff K")
    ax.set_ylabel("NDCG@K")
    ax.legend()
    _save(fig, figures_dir / "fig12_ndcg_vs_k.png")

    # fig15: popularity bias vs coverage
    fig, ax1 = plt.subplots(figsize=(7.5, 4.3))
    ax1.bar(x - 0.18, comp_df["AvgPopularity@10"], 0.36, color="#8172B3", label="Avg Popularity@10")
    ax1.set_ylabel("Avg Training Ratings of Top-10 Picks", color="#8172B3")
    ax1.set_xticks(x)
    ax1.set_xticklabels(comp_df["Model"], rotation=15)
    ax2 = ax1.twinx()
    ax2.plot(x + 0.18, comp_df["Coverage@10"] * 100.0, marker="D", color="#C44E52", label="Coverage@10 (%)")
    ax2.set_ylabel("Catalog Coverage@10 (%)", color="#C44E52")
    ax1.set_title("Popularity Bias vs. Catalog Coverage (Test Split)")
    _save(fig, figures_dir / "fig15_popularity_bias.png")


def plot_ablation_charts(
    field_df: pd.DataFrame, svd_df: pd.DataFrame, figures_dir: Path = config.FIGURES_DIR
) -> None:
    """Generate fig13 (TF-IDF field ablation) and fig14 (SVD factors sensitivity)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    x = np.arange(len(field_df))
    w = 0.35
    ax.bar(x - w / 2, field_df["NDCG@10"], w, label="NDCG@10", color="#4C72B0")
    ax.bar(x + w / 2, field_df["P@10"], w, label="P@10", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(field_df["Setting"], rotation=15)
    ax.set_title("TF-IDF Field Ablation Study (Test Split)")
    ax.set_ylabel("Score")
    ax.legend()
    _save(fig, figures_dir / "fig13_ablation_fields.png")

    fig, ax1 = plt.subplots(figsize=(7.2, 4.3))
    ax1.plot(svd_df["factors"], svd_df["RMSE"], marker="o", color="#C44E52", label="RMSE")
    ax1.set_xlabel("SVD Latent Factors")
    ax1.set_ylabel("RMSE", color="#C44E52")
    ax2 = ax1.twinx()
    ax2.plot(svd_df["factors"], svd_df["NDCG@10"], marker="s", color="#4C72B0", label="NDCG@10")
    ax2.set_ylabel("NDCG@10", color="#4C72B0")
    ax1.set_title("SVD Latent Factors vs. RMSE and NDCG@10")
    _save(fig, figures_dir / "fig14_svd_factors.png")
