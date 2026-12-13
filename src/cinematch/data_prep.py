"""Data loading, cleaning, and preparation for CineMatch."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pandas as pd

from cinematch import config


def validate_raw_files(raw_dir: Path = config.RAW_DATA_DIR) -> None:
    """Verify all required Kaggle CSV files exist in ``raw_dir``."""
    missing = [f for f in config.REQUIRED_RAW_FILES if not (raw_dir / f).is_file()]
    if missing:
        missing_str = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing raw dataset file(s) in {raw_dir}: {missing_str}. "
            f"Download 'The Movies Dataset' from {config.KAGGLE_DATASET_URL} "
            "and place all 5 CSVs in data/raw/."
        )


def safe_literal_eval(value: Any) -> list[dict[str, Any]]:
    """Parse a Python-literal list string safely, returning [] on failure."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError, TypeError):
        return []


def _extract_names(items: list[dict[str, Any]], limit: int | None = None) -> list[str]:
    names = [str(x["name"]).strip() for x in items if isinstance(x, dict) and x.get("name")]
    return names[:limit] if limit is not None else names


def _extract_director(crew: list[dict[str, Any]]) -> str:
    for member in crew:
        if isinstance(member, dict) and member.get("job") == "Director":
            name = member.get("name")
            if name:
                return str(name).strip()
    return ""


def _load_clean_metadata(raw_dir: Path) -> pd.DataFrame:
    meta = pd.read_csv(raw_dir / "movies_metadata.csv", low_memory=False)
    meta["id"] = pd.to_numeric(meta["id"], errors="coerce")
    meta = meta.dropna(subset=["id"]).copy()
    meta["id"] = meta["id"].astype(int)
    meta = meta.drop_duplicates(subset=["id"]).copy()

    credits = pd.read_csv(raw_dir / "credits.csv")
    credits["id"] = pd.to_numeric(credits["id"], errors="coerce")
    credits = credits.dropna(subset=["id"]).copy()
    credits["id"] = credits["id"].astype(int)
    credits = credits.drop_duplicates(subset=["id"])

    keywords = pd.read_csv(raw_dir / "keywords.csv")
    keywords["id"] = pd.to_numeric(keywords["id"], errors="coerce")
    keywords = keywords.dropna(subset=["id"]).copy()
    keywords["id"] = keywords["id"].astype(int)
    keywords = keywords.drop_duplicates(subset=["id"])

    merged = meta.merge(credits[["id", "cast", "crew"]], on="id", how="left")
    merged = merged.merge(keywords[["id", "keywords"]], on="id", how="left")
    return merged


def _build_movies_catalog(merged: pd.DataFrame, valid_tmdb_ids: set[int]) -> pd.DataFrame:
    df = merged[merged["id"].isin(valid_tmdb_ids)].copy()

    df["genres"] = df["genres"].apply(lambda v: _extract_names(safe_literal_eval(v)))
    df["keywords"] = df["keywords"].apply(lambda v: _extract_names(safe_literal_eval(v)))
    df["cast"] = df["cast"].apply(
        lambda v: _extract_names(safe_literal_eval(v), limit=config.TOP_CAST)
    )
    df["director"] = df["crew"].apply(lambda v: _extract_director(safe_literal_eval(v)))

    for col in ("title", "overview", "tagline", "poster_path"):
        df[col] = df[col].fillna("").astype(str).str.strip()

    empty_mask = (df["overview"] == "") & (df["genres"].str.len() == 0)
    df = df[~empty_mask].copy()

    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0).astype(float)
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0.0).astype(float)
    years = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    df["year"] = years.astype("Int64")

    df = df.sort_values("id").reset_index(drop=True)
    df["idx"] = df.index.astype(int)
    df["tmdb_id"] = df["id"].astype(int)

    cols = [
        "idx",
        "tmdb_id",
        "title",
        "year",
        "genres",
        "keywords",
        "cast",
        "director",
        "overview",
        "tagline",
        "vote_average",
        "vote_count",
        "poster_path",
    ]
    return df[cols].copy()


def _build_ratings(
    raw_dir: Path, links: pd.DataFrame, tmdb_to_idx: dict[int, int]
) -> pd.DataFrame:
    ratings = pd.read_csv(raw_dir / "ratings_small.csv")
    ratings = ratings.merge(links[["movieId", "tmdbId"]], on="movieId", how="inner")
    ratings["idx"] = ratings["tmdbId"].map(tmdb_to_idx)
    ratings = ratings.dropna(subset=["idx"]).copy()
    ratings["idx"] = ratings["idx"].astype(int)
    ratings["userId"] = ratings["userId"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)
    ratings["timestamp"] = ratings["timestamp"].astype(int)
    ratings = ratings.sort_values("timestamp").reset_index(drop=True)
    return ratings[["userId", "idx", "rating", "timestamp"]].copy()


def prepare_data(
    raw_dir: Path = config.RAW_DATA_DIR,
    processed_dir: Path = config.PROCESSED_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Load, clean, merge, and persist processed ``movies.pkl`` and ``ratings.pkl``."""
    validate_raw_files(raw_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    links = pd.read_csv(raw_dir / "links_small.csv")
    links = links.dropna(subset=["movieId", "tmdbId"]).copy()
    links["movieId"] = links["movieId"].astype(int)
    links["tmdbId"] = links["tmdbId"].astype(int)
    links = links.drop_duplicates(subset=["movieId"]).copy()

    merged = _load_clean_metadata(raw_dir)
    movies = _build_movies_catalog(merged, set(links["tmdbId"].tolist()))
    tmdb_to_idx = dict(zip(movies["tmdb_id"], movies["idx"]))

    ratings = _build_ratings(raw_dir, links, tmdb_to_idx)

    stats = ratings.groupby("idx")["rating"].agg(n_ratings="count", mean_rating="mean")
    movies = movies.merge(stats, on="idx", how="left")
    movies["n_ratings"] = movies["n_ratings"].fillna(0).astype(int)
    movies["mean_rating"] = movies["mean_rating"].fillna(0.0).astype(float)

    movies.to_pickle(processed_dir / "movies.pkl")
    ratings.to_pickle(processed_dir / "ratings.pkl")

    n_users = int(ratings["userId"].nunique())
    n_movies = int(len(movies))
    n_ratings = int(len(ratings))
    sparsity = 1.0 - (n_ratings / (n_users * n_movies)) if n_users and n_movies else 1.0
    summary = {
        "n_users": n_users,
        "n_movies": n_movies,
        "n_ratings": n_ratings,
        "sparsity": sparsity,
    }
    return movies, ratings, summary
