"""Tests for the CineMatch public facade API (Phase 7)."""

import pytest

from cinematch.engine import CineMatch, GroupResult, ProfileResult, Rec


def test_engine_end_to_end_modes() -> None:
    engine = CineMatch.load()
    assert len(engine.popular_for_rating(50)) == 50

    matches = engine.search_titles("The Dark Knight", limit=5)
    assert len(matches) >= 1
    dk_idx = matches[0][0]

    sim_recs = engine.similar(dk_idx, k=5)
    assert len(sim_recs) == 5 and all(isinstance(r, Rec) for r in sim_recs)
    assert all(r.idx != dk_idx and r.reason for r in sim_recs)

    search_recs = engine.search("a slow emotional film about friendship", k=5)
    assert len(search_recs) == 5 and all(r.reason for r in search_recs)

    pop_picks = [idx for idx, _ in engine.popular_for_rating(10)]
    prof_res = engine.profile({i: 4.5 for i in pop_picks[:6]}, k=5)
    assert isinstance(prof_res, ProfileResult)
    assert len(prof_res.recs) == 5 and prof_res.taste is not None
    assert all(r.idx not in pop_picks[:6] for r in prof_res.recs)

    grp_res = engine.group({"A": pop_picks[0], "B": pop_picks[1], "C": pop_picks[2]}, k=5)
    assert isinstance(grp_res, GroupResult)
    assert len(grp_res.recs) == 5 and "label" in grp_res.fairness

    with pytest.raises(ValueError):
        engine.search("   ")
    with pytest.raises(ValueError):
        engine.group({"Solo": pop_picks[0]})
    with pytest.raises(ValueError):
        engine.profile({pop_picks[0]: 5.0})
