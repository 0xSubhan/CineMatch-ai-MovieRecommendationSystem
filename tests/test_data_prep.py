"""Tests for processed dataset integrity (Phase 1)."""

import pandas as pd

from cinematch import config


def test_processed_movies_schema() -> None:
    movies = pd.read_pickle(config.PROCESSED_DATA_DIR / "movies.pkl")
    assert len(movies) > 8000
    assert movies["idx"].is_unique
    assert (movies["idx"].to_numpy() == range(len(movies))).all()
    assert movies["tmdb_id"].is_unique
    for col in ("title", "genres", "keywords", "cast", "director"):
        assert not movies[col].isna().any()


def test_processed_ratings_schema() -> None:
    movies = pd.read_pickle(config.PROCESSED_DATA_DIR / "movies.pkl")
    ratings = pd.read_pickle(config.PROCESSED_DATA_DIR / "ratings.pkl")
    assert set(["userId", "idx", "rating", "timestamp"]).issubset(ratings.columns)
    assert ratings["idx"].isin(movies["idx"]).all()
    assert ratings["timestamp"].is_monotonic_increasing
    assert (ratings["rating"] >= 0.5).all() and (ratings["rating"] <= 5.0).all()
