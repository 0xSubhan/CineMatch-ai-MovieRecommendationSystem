"""Exploratory data analysis tables and report figures for CineMatch."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from cinematch import config

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10})


def build_dataset_summary(movies: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Compute dataset summary metrics for ``tab01_dataset_summary.csv``."""
    n_users = int(ratings["userId"].nunique())
    n_movies = int(len(movies))
    n_ratings = int(len(ratings))
    sparsity_pct = (1.0 - n_ratings / (n_users * n_movies)) * 100.0
    ts_min = pd.to_datetime(ratings["timestamp"].min(), unit="s").strftime("%Y-%m-%d")
    ts_max = pd.to_datetime(ratings["timestamp"].max(), unit="s").strftime("%Y-%m-%d")

    rows = [
        ("Users", f"{n_users:,}"),
        ("Movies (catalog)", f"{n_movies:,}"),
        ("Ratings", f"{n_ratings:,}"),
        ("Sparsity (%)", f"{sparsity_pct:.2f}%"),
        ("Avg ratings / user", f"{n_ratings / n_users:.2f}"),
        ("Avg ratings / movie", f"{n_ratings / n_movies:.2f}"),
        ("Rating range", f"{ratings['rating'].min():.1f} - {ratings['rating'].max():.1f}"),
        ("Mean rating", f"{ratings['rating'].mean():.3f}"),
        ("Date range", f"{ts_min} to {ts_max}"),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value"])


def _save_fig(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def _plot_rating_charts(ratings: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    counts = ratings["rating"].value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color="#4C72B0", edgecolor="white")
    ax.set_title("Distribution of User Ratings")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    _save_fig(fig, figures_dir / "fig01_rating_distribution.png")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    per_user = ratings.groupby("userId").size()
    ax.hist(per_user, bins=40, color="#55A868", edgecolor="white")
    ax.axvline(per_user.median(), color="#C44E52", linestyle="--", label=f"Median: {per_user.median():.0f}")
    ax.set_title("Ratings per User")
    ax.set_xlabel("Number of Ratings")
    ax.set_ylabel("Number of Users")
    ax.legend()
    _save_fig(fig, figures_dir / "fig02_ratings_per_user.png")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    per_movie = ratings.groupby("idx").size().sort_values(ascending=False).values
    ax.plot(np.arange(1, len(per_movie) + 1), per_movie, color="#4C72B0", linewidth=1.8)
    ax.set_yscale("log")
    ax.set_title("Ratings per Movie (Long-Tail Distribution)")
    ax.set_xlabel("Movie Rank (by rating count)")
    ax.set_ylabel("Rating Count (log scale)")
    _save_fig(fig, figures_dir / "fig03_ratings_per_movie_longtail.png")


def _plot_catalog_charts(movies: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    genre_counts = movies["genres"].explode().dropna().value_counts().head(15).sort_values()
    ax.barh(genre_counts.index, genre_counts.values, color="#8172B3")
    ax.set_title("Top 15 Movie Genres in Catalog")
    ax.set_xlabel("Number of Movies")
    ax.set_ylabel("Genre")
    _save_fig(fig, figures_dir / "fig04_genre_counts.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    years = movies["year"].dropna().astype(int)
    years = years[(years >= 1920) & (years <= 2020)]
    ax.hist(years, bins=40, color="#DD8452", edgecolor="white")
    ax.set_title("Movies per Release Year (1920-2020)")
    ax.set_xlabel("Release Year")
    ax.set_ylabel("Number of Movies")
    _save_fig(fig, figures_dir / "fig05_movies_per_year.png")


def _plot_popularity_and_sparsity(
    movies: pd.DataFrame, ratings: pd.DataFrame, figures_dir: Path
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rated = movies[movies["n_ratings"] > 0]
    ax.scatter(rated["n_ratings"], rated["mean_rating"], alpha=0.35, s=18, color="#4C72B0")
    ax.set_xscale("log")
    ax.set_title("Mean Movie Rating vs. Popularity (Rating Count)")
    ax.set_xlabel("Number of Ratings (log scale)")
    ax.set_ylabel("Mean User Rating")
    _save_fig(fig, figures_dir / "fig06_rating_vs_popularity.png")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    total_cells = movies.shape[0] * ratings["userId"].nunique()
    observed = len(ratings)
    missing = total_cells - observed
    bars = ax.bar(
        ["Observed Ratings", "Missing Entries"],
        [observed, missing],
        color=["#55A868", "#C44E52"],
    )
    ax.set_yscale("log")
    ax.set_title(f"User-Movie Matrix Sparsity ({100.0 * missing / total_cells:.2f}% Missing)")
    ax.set_ylabel("Number of Cells (log scale)")
    for bar, val in zip(bars, [observed, missing]):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:,}", ha="center", va="bottom")
    _save_fig(fig, figures_dir / "fig07_sparsity_summary.png")


def generate_eda_assets(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    figures_dir: Path = config.FIGURES_DIR,
    tables_dir: Path = config.TABLES_DIR,
) -> pd.DataFrame:
    """Generate ``tab01_dataset_summary.csv`` and ``fig01``..``fig07`` PNGs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary_df = build_dataset_summary(movies, ratings)
    summary_df.to_csv(tables_dir / "tab01_dataset_summary.csv", index=False)

    _plot_rating_charts(ratings, figures_dir)
    _plot_catalog_charts(movies, figures_dir)
    _plot_popularity_and_sparsity(movies, ratings, figures_dir)
    return summary_df
