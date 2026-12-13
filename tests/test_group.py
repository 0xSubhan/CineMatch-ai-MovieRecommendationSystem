"""Tests for Group Mode (Phase 5)."""

import joblib
import pandas as pd
import pytest

from cinematch import config
from cinematch.features import load_tfidf_matrix
from cinematch.group import score_group
from cinematch.models.content import ContentModel


def test_group_mode_strategies_and_validation() -> None:
    movies = pd.read_pickle(config.PROCESSED_DATA_DIR / "movies.pkl")
    content = ContentModel(load_tfidf_matrix())
    item_cf = joblib.load(config.MODELS_DIR / "item_cf.pkl")

    with pytest.raises(ValueError):
        score_group({"Solo": 0}, movies, content, item_cf)

    toy = int(movies[movies["title"] == "Toy Story"].iloc[0]["idx"])
    godfather = int(movies[movies["title"] == "The Godfather"].iloc[0]["idx"])
    inception = int(movies[movies["title"] == "Inception"].iloc[0]["idx"])
    picks = {"Ali": toy, "Sara": godfather, "Zain": inception}

    avg_res, avg_fair, _ = score_group(picks, movies, content, item_cf, strategy="average", k=5)
    lm_res, lm_fair, _ = score_group(picks, movies, content, item_cf, strategy="least_misery", k=5)

    assert len(avg_res) == 5 and len(lm_res) == 5
    for rec_idx, score, per_friend in lm_res:
        assert rec_idx not in picks.values()
        assert score <= sum(per_friend.values()) / len(per_friend) + 1e-6
    assert float(lm_fair["min"]) >= float(avg_fair["min"]) - 1e-6
