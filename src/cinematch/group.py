"""Group Mode recommendations supporting Average and Least Misery aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cinematch import config
from cinematch.gems import quality_gate_mask, rerank_hidden_gems
from cinematch.models.collaborative import ItemItemCF
from cinematch.models.content import ContentModel
from cinematch.models.hybrid import min_max_norm


def fairness_label(spread: float) -> str:
    """Classify group score spread into a human-readable fairness label."""
    if spread <= config.FAIRNESS_BALANCED_SPREAD:
        return "Balanced"
    if spread <= config.FAIRNESS_MOSTLY_FAIR_SPREAD:
        return "Mostly fair"
    return "Uneven"


def compute_friend_sim_vector(
    fav_idx: int,
    content: ContentModel,
    item_cf: ItemItemCF,
    beta: float = config.GROUP_BETA,
) -> np.ndarray:
    """Blend TF-IDF and item-item CF similarity from ``fav_idx``, normalised to [0, 1]."""
    c_sim = np.maximum(content.sim_vector(fav_idx), 0.0)
    cf_sim = np.maximum(item_cf.sim_vector(fav_idx), 0.0)
    if float(np.max(cf_sim)) <= 1e-9:
        return min_max_norm(c_sim)
    blended = beta * min_max_norm(c_sim) + (1.0 - beta) * min_max_norm(cf_sim)
    return min_max_norm(blended)


def _summarize_group_picks(
    ranked: list[tuple[int, float]],
    sim_matrix: np.ndarray,
    friend_names: list[str],
) -> tuple[list[tuple[int, float, dict[str, float]]], dict[str, float | str]]:
    results: list[tuple[int, float, dict[str, float]]] = []
    mins, spreads, stds = [], [], []
    for rec_idx, score in ranked:
        per_friend = {
            name: float(sim_matrix[f_pos, rec_idx]) for f_pos, name in enumerate(friend_names)
        }
        vals = list(per_friend.values())
        m_val = float(min(vals))
        mins.append(m_val)
        spreads.append(float(max(vals) - m_val))
        stds.append(float(np.std(vals)))
        results.append((rec_idx, score, per_friend))

    mean_spread = float(np.mean(spreads)) if spreads else 0.0
    fairness: dict[str, float | str] = {
        "min": float(np.mean(mins)) if mins else 0.0,
        "spread": mean_spread,
        "std": float(np.mean(stds)) if stds else 0.0,
        "label": fairness_label(mean_spread),
    }
    return results, fairness


def score_group(
    picks: dict[str, int],
    movies: pd.DataFrame,
    content: ContentModel,
    item_cf: ItemItemCF,
    strategy: str = "least_misery",
    k: int = 5,
    gems: bool = False,
    lam: float = config.DEFAULT_LAMBDA,
    beta: float = config.GROUP_BETA,
) -> tuple[list[tuple[int, float, dict[str, float]]], dict[str, float | str], list[str]]:
    """Compute top-k group picks, fairness summary, and any input warnings."""
    if not (config.GROUP_MIN <= len(picks) <= config.GROUP_MAX):
        raise ValueError(
            f"Group Mode requires {config.GROUP_MIN} to {config.GROUP_MAX} friends; got {len(picks)}."
        )
    if strategy not in ("average", "least_misery"):
        raise ValueError(f"Unknown group strategy '{strategy}'. Choose 'average' or 'least_misery'.")

    n_items = len(movies)
    warnings: list[str] = []
    friend_names = list(picks.keys())
    fav_idxs = [int(picks[name]) for name in friend_names]
    for idx in fav_idxs:
        if not 0 <= idx < n_items:
            raise ValueError(f"Invalid movie index {idx}.")
    if len(set(fav_idxs)) < len(fav_idxs):
        warnings.append("Multiple friends picked the same favourite movie.")

    sim_matrix = np.vstack(
        [compute_friend_sim_vector(idx, content, item_cf, beta=beta) for idx in fav_idxs]
    )
    agg = np.mean(sim_matrix, axis=0) if strategy == "average" else np.min(sim_matrix, axis=0)

    eligible = quality_gate_mask(movies)
    eligible[fav_idxs] = False
    cand_idxs = np.where(eligible)[0]
    order = np.argsort(-agg[cand_idxs])

    if gems:
        pool = min(config.GEMS_CANDIDATE_POOL, len(order))
        top_pos = order[:pool]
        ranked = rerank_hidden_gems(cand_idxs[top_pos], agg[cand_idxs[top_pos]], movies, k=k, lam=lam)
    else:
        ranked = [(int(cand_idxs[p]), float(agg[cand_idxs[p]])) for p in order[:k]]

    results, fairness = _summarize_group_picks(ranked, sim_matrix, friend_names)
    return results, fairness, warnings
