"""Template-based explanation generator for CineMatch recommendations."""

from __future__ import annotations

from collections import Counter

import pandas as pd


def _collect_seed_overlaps(
    rec_row: pd.Series,
    movies: pd.DataFrame,
    seed_idxs: list[int],
    seed_sims: dict[int, float] | None = None,
) -> list[str]:
    reasons: list[str] = []
    rec_dir = str(rec_row["director"] or "").strip()
    rec_genres = set(rec_row["genres"] or [])
    rec_keywords = set(rec_row["keywords"] or [])
    rec_cast = set(rec_row["cast"] or [])

    shared_genres: Counter[str] = Counter()
    shared_keywords: Counter[str] = Counter()
    dir_seed: str | None = None
    cast_hit: tuple[str, str] | None = None

    for s_idx in seed_idxs:
        seed = movies.iloc[s_idx]
        s_title = str(seed["title"])
        if rec_dir and dir_seed is None and str(seed["director"] or "").strip() == rec_dir:
            dir_seed = s_title
        for g in rec_genres.intersection(seed["genres"] or []):
            shared_genres[g] += 1
        for kw in rec_keywords.intersection(seed["keywords"] or []):
            shared_keywords[kw] += 1
        if cast_hit is None:
            for actor in rec_row["cast"] or []:
                if actor in (seed["cast"] or []):
                    cast_hit = (actor, s_title)
                    break

    if dir_seed:
        reasons.append(f"Directed by {rec_dir}, like {dir_seed}.")
    if shared_genres:
        top_g = [g for g, _ in shared_genres.most_common(3)]
        reasons.append(f"Shares genres: {', '.join(top_g)}.")
    if shared_keywords:
        top_kw = [kw for kw, _ in shared_keywords.most_common(3)]
        reasons.append(f"Similar themes: {', '.join(top_kw)}.")
    if cast_hit:
        reasons.append(f"Features {cast_hit[0]}, who also stars in {cast_hit[1]}.")
    if seed_sims:
        best_seed, best_sim = max(seed_sims.items(), key=lambda kv: kv[1])
        if best_sim > 0.05:
            reasons.append(
                f"Most similar to {movies.iloc[best_seed]['title']} (similarity {best_sim:.2f})."
            )
    return reasons


def explain_recommendation(
    rec_idx: int,
    movies: pd.DataFrame,
    seed_idxs: list[int] | None = None,
    seed_sims: dict[int, float] | None = None,
    mode: str = "similar",
    search_score: float | None = None,
    per_friend: dict[str, float] | None = None,
) -> str:
    """Return a concise, non-empty explanation string for recommendation ``rec_idx``."""
    rec_row = movies.iloc[rec_idx]
    reasons: list[str] = []

    if mode == "search" and search_score is not None:
        reasons.append(f"Matches your description (semantic similarity {search_score:.2f}).")
        genres = list(rec_row["genres"] or [])[:2]
        if genres:
            reasons.append(f"Genres: {', '.join(genres)}.")
    elif mode == "group" and per_friend:
        ordered = sorted(per_friend.items(), key=lambda kv: kv[1], reverse=True)
        top_two = ordered[:2]
        min_score = ordered[-1][1]
        parts = [f"{name}'s pick ({score:.2f})" for name, score in top_two]
        reasons.append(f"Closest to {' and '.join(parts)}; weakest match {min_score:.2f}.")

    if seed_idxs:
        reasons.extend(_collect_seed_overlaps(rec_row, movies, seed_idxs, seed_sims))

    if not reasons:
        genres = list(rec_row["genres"] or [])[:2]
        if genres:
            return f"Highly rated {', '.join(genres)} pick with strong audience appeal."
        return "Highly rated by viewers with similar taste."
    return " • ".join(reasons[:3])
