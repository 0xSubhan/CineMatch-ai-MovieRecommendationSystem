"""Create-My-Profile cold-start recommender and taste profile analytics."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from cinematch import config
from cinematch.gems import quality_gate_mask, rerank_hidden_gems
from cinematch.models.collaborative import ItemItemCF
from cinematch.models.content import ContentModel
from cinematch.models.hybrid import HybridModel


def compute_taste_profile(
    ratings: dict[int, float], movies: pd.DataFrame, top_n: int = 5
) -> dict[str, pd.DataFrame]:
    """Aggregate rating-weighted top genres, directors, and actors from user ratings."""
    weights = {"genres": defaultdict(float), "director": defaultdict(float), "cast": defaultdict(float)}
    counts = {"genres": defaultdict(int), "director": defaultdict(int), "cast": defaultdict(int)}

    for idx, rating in ratings.items():
        row = movies.iloc[int(idx)]
        for g in row["genres"] or []:
            weights["genres"][g] += float(rating)
            counts["genres"][g] += 1
        director = str(row["director"] or "").strip()
        if director:
            weights["director"][director] += float(rating)
            counts["director"][director] += 1
        for actor in row["cast"] or []:
            weights["cast"][actor] += float(rating)
            counts["cast"][actor] += 1

    out: dict[str, pd.DataFrame] = {}
    mapping = {"genres": "genres", "directors": "director", "actors": "cast"}
    for out_key, src_key in mapping.items():
        items = sorted(weights[src_key].items(), key=lambda kv: kv[1], reverse=True)[:top_n]
        out[out_key] = pd.DataFrame(
            [{"name": k, "score": round(v, 2), "count": counts[src_key][k]} for k, v in items],
            columns=["name", "score", "count"],
        )
    return out


def recommend_from_profile(
    ratings: dict[int, float],
    movies: pd.DataFrame,
    content: ContentModel,
    item_cf: ItemItemCF,
    alpha: float = config.DEFAULT_ALPHA,
    k: int = 10,
    gems: bool = False,
    lam: float = config.DEFAULT_LAMBDA,
) -> tuple[list[tuple[int, float]], list[int], dict[str, pd.DataFrame], list[str]]:
    """Recommend movies for a temporary user profile of 3-10 ratings."""
    if not (3 <= len(ratings) <= 10):
        raise ValueError("Please rate between 5 and 10 movies (minimum 3) to build your profile.")

    n_items = len(movies)
    clean_ratings: dict[int, float] = {}
    for idx, val in ratings.items():
        idx_i = int(idx)
        val_f = float(val)
        if not 0 <= idx_i < n_items:
            raise ValueError(f"Invalid movie index {idx_i}.")
        if not 0.5 <= val_f <= 5.0:
            raise ValueError(f"Ratings must be between 0.5 and 5.0, got {val_f}.")
        clean_ratings[idx_i] = val_f

    warnings: list[str] = []
    if len(clean_ratings) < 5:
        warnings.append("Rating at least 5 movies improves recommendation quality.")

    item_idxs = np.array(list(clean_ratings.keys()), dtype=np.int32)
    rating_vals = np.array(list(clean_ratings.values()), dtype=np.float32)

    profile_vec = content.build_user_profile(item_idxs, rating_vals)
    c_scores = content.score_profile(profile_vec)
    cf_scores = item_cf.score_from_ratings(clean_ratings)
    hybrid = HybridModel(alpha=alpha)
    blended = hybrid.score(c_scores, cf_scores, has_cf_mask=item_cf.item_has_cf)

    eligible = quality_gate_mask(movies)
    eligible[item_idxs] = False
    cand_idxs = np.where(eligible)[0]
    cand_scores = blended[cand_idxs]
    order = np.argsort(-cand_scores)

    if gems:
        pool = min(config.GEMS_CANDIDATE_POOL, len(order))
        top_pos = order[:pool]
        ranked = rerank_hidden_gems(cand_idxs[top_pos], cand_scores[top_pos], movies, k=k, lam=lam)
    else:
        top_pos = order[:k]
        ranked = [(int(cand_idxs[p]), float(cand_scores[p])) for p in top_pos]

    liked = [idx for idx, r in clean_ratings.items() if r >= 4.0]
    if not liked:
        liked = [idx for idx, _ in sorted(clean_ratings.items(), key=lambda kv: kv[1], reverse=True)[:2]]

    taste = compute_taste_profile(clean_ratings, movies)
    return ranked, liked, taste, warnings
