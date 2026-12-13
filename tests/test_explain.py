"""Tests for explanation generator (Phase 5)."""

import numpy as np
import pandas as pd

from cinematch import config
from cinematch.explain import explain_recommendation


def test_explain_non_empty_for_100_random_pairs() -> None:
    movies = pd.read_pickle(config.PROCESSED_DATA_DIR / "movies.pkl")
    rng = np.random.default_rng(config.SEED)
    n = len(movies)

    concrete_hits = 0
    for _ in range(100):
        rec_idx = int(rng.integers(0, n))
        seeds = [int(rng.integers(0, n)) for _ in range(3)]
        reason = explain_recommendation(
            rec_idx,
            movies,
            seed_idxs=seeds,
            seed_sims={s: float(rng.uniform(0.1, 0.7)) for s in seeds},
            mode="profile",
        )
        assert isinstance(reason, str) and len(reason.strip()) > 0
        if any(tag in reason for tag in ("Directed by", "Shares genres", "Similar themes", "Features", "Most similar")):
            concrete_hits += 1
    assert concrete_hits > 0
