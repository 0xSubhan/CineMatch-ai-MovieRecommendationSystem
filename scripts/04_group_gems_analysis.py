"""Phase 8 pipeline: group fairness, Hidden Gems, taste profile, and sample outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cinematch import config
from cinematch.engine import CineMatch
from cinematch.explain import explain_recommendation
from cinematch.group_gems_analysis import generate_phase8_figures_and_tables


def main() -> None:
    engine = CineMatch.load()
    ratings = pd.read_pickle(config.PROCESSED_DATA_DIR / "ratings.pkl")
    out = generate_phase8_figures_and_tables(engine, ratings)

    # Explanation sanity check (100 random recs)
    rng = np.random.default_rng(config.SEED)
    n = len(engine.movies)
    concrete = 0
    for _ in range(100):
        rec_idx = int(rng.integers(0, n))
        seeds = [int(rng.integers(0, n)) for _ in range(3)]
        reason = explain_recommendation(rec_idx, engine.movies, seed_idxs=seeds, mode="profile")
        assert reason.strip()
        if any(k in reason for k in ("Directed by", "Shares genres", "Similar themes", "Features", "Most similar")):
            concrete += 1

    print(out["group_summary"].to_string(index=False))
    print(out["gems_summary"].to_string(index=False))
    print(f"PHASE 8 OK: concrete_explanations={concrete}/100")


if __name__ == "__main__":
    main()
