"""Hidden Gems popularity-penalised re-ranker and shared quality gate."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cinematch import config
from cinematch.models.hybrid import min_max_norm


def quality_gate_mask(movies: pd.DataFrame) -> np.ndarray:
    """Return boolean mask of catalog movies passing the base recommendation quality gate."""
    votes_ok = movies["vote_count"].to_numpy(dtype=np.float32) >= config.MIN_VOTES_REC
    n_rat = movies["n_ratings"].to_numpy(dtype=np.float32)
    v_avg = movies["vote_average"].to_numpy(dtype=np.float32)
    low_quality = (n_rat < config.QUALITY_MIN_RATINGS) & (v_avg < config.QUALITY_MIN_VOTE_AVG)
    return votes_ok & (~low_quality)


def rerank_hidden_gems(
    candidate_idxs: np.ndarray,
    candidate_scores: np.ndarray,
    movies: pd.DataFrame,
    k: int,
    lam: float = config.DEFAULT_LAMBDA,
) -> list[tuple[int, float]]:
    """Screen top candidates for quality and re-rank by ``rel_norm - lam * pop_norm``."""
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"Hidden Gems lambda must be between 0 and 1, got {lam}.")
    if len(candidate_idxs) == 0:
        return []

    sub = movies.iloc[candidate_idxs]
    gem_mask = (
        (sub["vote_count"].to_numpy(dtype=np.float32) >= config.GEMS_MIN_VOTES)
        & (sub["vote_average"].to_numpy(dtype=np.float32) >= config.GEMS_MIN_RATING)
    )
    if np.sum(gem_mask) >= min(k, 3):
        filt_idxs = candidate_idxs[gem_mask]
        filt_scores = candidate_scores[gem_mask]
    else:
        filt_idxs = candidate_idxs
        filt_scores = candidate_scores

    rel_norm = min_max_norm(filt_scores)
    log_pop = np.log1p(movies["vote_count"].to_numpy(dtype=np.float32)[filt_idxs])
    pop_norm = min_max_norm(log_pop)
    final_scores = rel_norm - float(lam) * pop_norm

    order = np.argsort(-final_scores)[:k]
    return [(int(filt_idxs[pos]), float(final_scores[pos])) for pos in order]
