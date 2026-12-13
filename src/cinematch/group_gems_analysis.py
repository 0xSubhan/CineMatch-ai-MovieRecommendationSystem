"""Group fairness, Hidden Gems, taste-profile, and sample-output analysis (Phase 8)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from cinematch import config
from cinematch.engine import CineMatch
from cinematch.evaluation import chronological_split, precision_recall_ndcg_at_k
from cinematch.gems import quality_gate_mask, rerank_hidden_gems
from cinematch.group import compute_friend_sim_vector
from cinematch.models.collaborative import ItemItemCF, SVDModel
from cinematch.models.content import ContentModel
from cinematch.models.hybrid import HybridModel
from cinematch.models.popularity import PopularityModel

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10})


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def _user_favourites(ratings: pd.DataFrame, eligible_mask: np.ndarray, seed: int) -> dict[int, int]:
    rng = np.random.default_rng(seed)
    favs: dict[int, int] = {}
    for uid, grp in ratings.groupby("userId"):
        sub = grp[eligible_mask[grp["idx"].to_numpy(dtype=int)]]
        if sub.empty:
            continue
        max_r = sub["rating"].max()
        cands = sub.loc[sub["rating"] == max_r, "idx"].to_numpy(dtype=int)
        favs[int(uid)] = int(rng.choice(cands))
    return favs


def evaluate_group_fairness(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    content: ContentModel,
    item_cf: ItemItemCF,
    n_groups: int = 300,
    sizes: tuple[int, ...] = (2, 3, 4),
    k: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate 300 random groups per size comparing Average, Least Misery, and Popularity."""
    rng = np.random.default_rng(config.SEED)
    eligible = quality_gate_mask(movies)
    fav_map = _user_favourites(ratings, eligible, config.SEED)
    users = sorted(fav_map.keys())
    pop_order = [i for i, _ in PopularityModel().fit(ratings, len(movies)).top_k(k + 20) if eligible[i]]
    sim_cache = {idx: compute_friend_sim_vector(idx, content, item_cf) for idx in set(fav_map.values())}

    raw_rows: list[dict[str, Any]] = []
    for sz in sizes:
        for _ in range(n_groups):
            fav_idxs = [fav_map[int(u)] for u in rng.choice(users, size=sz, replace=False)]
            mat = np.vstack([sim_cache[idx] for idx in fav_idxs])
            mask = eligible.copy()
            mask[fav_idxs] = False
            cand_idxs = np.where(mask)[0]
            picks_map = {
                "Average": cand_idxs[np.argsort(-np.mean(mat, axis=0)[cand_idxs])[:k]],
                "Least Misery": cand_idxs[np.argsort(-np.min(mat, axis=0)[cand_idxs])[:k]],
                "Popularity": np.array([i for i in pop_order if i not in set(fav_idxs)][:k], dtype=int),
            }
            for strat, top_idxs in picks_map.items():
                sub = mat[:, top_idxs]
                min_sim = float(np.mean(np.min(sub, axis=0)))
                raw_rows.append(
                    {
                        "GroupSize": sz,
                        "Strategy": strat,
                        "MeanSimilarity": float(np.mean(sub)),
                        "MinSimilarity": min_sim,
                        "Spread": float(np.mean(np.max(sub, axis=0) - np.min(sub, axis=0))),
                        "Std": float(np.mean(np.std(sub, axis=0))),
                        "AboveThresh": float(min_sim >= 0.05),
                    }
                )

    raw_df = pd.DataFrame(raw_rows)
    summary = raw_df.groupby(["GroupSize", "Strategy"], as_index=False).agg(
        MeanSimilarity=("MeanSimilarity", "mean"),
        MinSimilarity=("MinSimilarity", "mean"),
        Spread=("Spread", "mean"),
        Std=("Std", "mean"),
        ShareMinAbove0_05=("AboveThresh", "mean"),
    )
    return summary, raw_df


def evaluate_hidden_gems(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    tfidf_matrix,
    alpha: float,
    lambdas: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6),
) -> pd.DataFrame:
    """Evaluate Hidden Gems lambda on popularity, coverage, long-tail share, and test NDCG@10."""
    _, _, test, train_val = chronological_split(ratings)
    n_items = len(movies)
    content = ContentModel(tfidf_matrix)
    svd = SVDModel(n_factors=config.SVD_FACTORS, seed=config.SEED).fit(train_val, n_items)
    hybrid = HybridModel(alpha=alpha)

    fit_by_user = {
        int(u): (g["idx"].to_numpy(dtype=np.int32), g["rating"].to_numpy(dtype=np.float32))
        for u, g in train_val.groupby("userId")
    }
    rel_by_user = {
        int(u): set(g.loc[g["rating"] >= 4.0, "idx"].astype(int).tolist())
        for u, g in test.groupby("userId")
    }
    eligible_users = sorted(u for u, rel in rel_by_user.items() if u in fit_by_user and len(rel) > 0)

    vc = movies["vote_count"].to_numpy(dtype=np.float64)
    top20_cutoff = float(np.percentile(vc, 80))
    user_pools = {}
    for u in eligible_users:
        seen_idxs, seen_vals = fit_by_user[u]
        c_sc = content.score_profile(content.build_user_profile(seen_idxs, seen_vals))
        h_sc = hybrid.score(c_sc, svd.predict_user(u))
        h_sc[seen_idxs] = -np.inf
        cand_order = np.argsort(-h_sc)[: config.GEMS_CANDIDATE_POOL]
        user_pools[u] = (cand_order, h_sc[cand_order])

    rows = []
    for lam in lambdas:
        ndcgs, mean_vcs, longtail_shares, covered = [], [], [], set()
        for u in eligible_users:
            cand_idxs, cand_sc = user_pools[u]
            top10 = np.array([i for i, _ in rerank_hidden_gems(cand_idxs, cand_sc, movies, k=10, lam=lam)], dtype=int)
            ndcgs.append(precision_recall_ndcg_at_k(top10, rel_by_user[u], k=10)[2])
            mean_vcs.append(float(np.mean(vc[top10])))
            longtail_shares.append(float(np.mean(vc[top10] < top20_cutoff)))
            covered.update(int(x) for x in top10)
        rows.append(
            {
                "lambda": lam,
                "MeanVoteCount": float(np.mean(mean_vcs)),
                "Coverage@10": len(covered) / n_items,
                "LongTailShare": float(np.mean(longtail_shares)),
                "NDCG@10": float(np.mean(ndcgs)),
            }
        )
    return pd.DataFrame(rows)


def _plot_group_and_gems_charts(grp_raw: pd.DataFrame, gems_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.boxplot(data=grp_raw, x="GroupSize", y="MinSimilarity", hue="Strategy", ax=axes[0])
    axes[0].set_title("Worst-Off Friend Similarity (Higher is Better)")
    axes[0].set_xlabel("Group Size")
    axes[0].set_ylabel("Min Friend Similarity")
    sns.boxplot(data=grp_raw, x="GroupSize", y="Spread", hue="Strategy", ax=axes[1])
    axes[1].set_title("Score Spread Across Friends (Lower is Fairer)")
    axes[1].set_xlabel("Group Size")
    axes[1].set_ylabel("Spread (Max - Min)")
    _save(fig, config.FIGURES_DIR / "fig16_group_fairness.png")

    fig, ax1 = plt.subplots(figsize=(7.5, 4.3))
    ax1.plot(gems_df["lambda"], gems_df["MeanVoteCount"], marker="o", color="#C44E52", label="Mean Vote Count")
    ax1.set_xlabel("Hidden Gems Penalty (lambda)")
    ax1.set_ylabel("Mean TMDB Vote Count", color="#C44E52")
    ax2 = ax1.twinx()
    ax2.plot(gems_df["lambda"], gems_df["LongTailShare"] * 100.0, marker="s", color="#55A868", label="Long-Tail %")
    ax2.plot(gems_df["lambda"], gems_df["NDCG@10"] * 1000.0, marker="^", linestyle="--", color="#4C72B0", label="NDCG@10 (x1000)")
    ax2.set_ylabel("Long-Tail % / Scaled NDCG", color="#4C72B0")
    ax1.set_title("Hidden Gems Trade-off: Popularity vs. Long-Tail & Relevance")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="best")
    _save(fig, config.FIGURES_DIR / "fig17_hidden_gems.png")


def _generate_taste_and_samples(engine: CineMatch) -> pd.DataFrame:
    def find_idx(title: str) -> int:
        return int(engine.movies[engine.movies["title"] == title].iloc[0]["idx"])

    demo_ratings = {
        find_idx("The Matrix"): 5.0,
        find_idx("Inception"): 5.0,
        find_idx("Interstellar"): 4.5,
        find_idx("Toy Story"): 4.0,
        find_idx("Titanic"): 3.0,
        find_idx("The Godfather"): 4.5,
    }
    prof_res = engine.profile(demo_ratings, k=5)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (key, title, col) in zip(
        axes,
        [("genres", "Top Genres", "#4C72B0"), ("directors", "Top Directors", "#55A868"), ("actors", "Top Actors", "#8172B3")],
    ):
        df = prof_res.taste[key].sort_values("score")
        ax.barh(df["name"], df["score"], color=col)
        ax.set_title(title)
        ax.set_xlabel("Weighted Score")
    _save(fig, config.FIGURES_DIR / "fig18_taste_profile_example.png")

    sample_rows = []
    mode_outputs = [
        ("Search", engine.search("a slow, emotional film about friendship", k=3)),
        ("Similar (The Dark Knight)", engine.similar(find_idx("The Dark Knight"), k=3)),
        ("Profile (Sci-Fi/Classics)", prof_res.recs[:3]),
        ("Group (Least Misery)", engine.group({"Ali": find_idx("Toy Story"), "Sara": find_idx("The Godfather"), "Zain": find_idx("Inception")}, k=3).recs),
    ]
    for mode_name, recs in mode_outputs:
        for r in recs:
            sample_rows.append(
                {
                    "Feature": mode_name,
                    "Title": f"{r.title} ({r.year})" if r.year else r.title,
                    "Genres": ", ".join(r.genres[:3]),
                    "Score": round(r.score, 3),
                    "Reason": r.reason,
                }
            )
    sample_df = pd.DataFrame(sample_rows)
    sample_df.to_csv(config.TABLES_DIR / "tab06_sample_recommendations.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.axis("off")
    disp_df = sample_df.head(8).copy()
    disp_df["Reason"] = disp_df["Reason"].str.slice(0, 68) + "..."
    tbl = ax.table(cellText=disp_df.values, colLabels=disp_df.columns, loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.0, 1.45)
    ax.set_title("Sample Recommendations and Explanations Across Modes", pad=12)
    _save(fig, config.FIGURES_DIR / "fig19_example_search_results.png")
    return sample_df


def generate_phase8_figures_and_tables(engine: CineMatch, ratings: pd.DataFrame) -> dict[str, Any]:
    """Produce fig16-fig19 and tab04-tab06."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    grp_summary, grp_raw = evaluate_group_fairness(engine.movies, ratings, engine.content, engine.item_cf)
    grp_summary.to_csv(config.TABLES_DIR / "tab04_group_results.csv", index=False)

    gems_df = evaluate_hidden_gems(engine.movies, ratings, engine.content.matrix, engine.alpha)
    gems_df.to_csv(config.TABLES_DIR / "tab05_gems_results.csv", index=False)

    _plot_group_and_gems_charts(grp_raw, gems_df)
    sample_df = _generate_taste_and_samples(engine)
    return {"group_summary": grp_summary, "gems_summary": gems_df, "samples": sample_df}
