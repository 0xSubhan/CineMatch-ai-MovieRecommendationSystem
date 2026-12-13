"""Per-field TF-IDF feature engineering and sparse matrix persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from cinematch import config


def _clean_token(token: str) -> str:
    return "".join(str(token).lower().split())


def _field_to_strings(movies: pd.DataFrame, field: str) -> list[str]:
    if field == "overview":
        combined = (
            movies["overview"].fillna("").astype(str)
            + " "
            + movies["tagline"].fillna("").astype(str)
        )
        return combined.str.strip().tolist()
    if field == "director":
        return [_clean_token(val) if val else "" for val in movies["director"].fillna("")]
    return [
        " ".join(_clean_token(tok) for tok in (vals or []) if _clean_token(tok))
        for vals in movies[field]
    ]


def build_tfidf_features(
    movies: pd.DataFrame,
    field_weights: dict[str, float] | None = None,
) -> tuple[sparse.csr_matrix, dict[str, sparse.csr_matrix]]:
    """Build per-field TF-IDF matrices and the L2-normalised weighted combination."""
    weights = field_weights or config.FIELD_WEIGHTS
    field_matrices: dict[str, sparse.csr_matrix] = {}

    for field in weights:
        corpus = _field_to_strings(movies, field)
        if field == "overview":
            vec = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                min_df=2,
                max_features=20000,
                sublinear_tf=True,
                dtype=np.float32,
            )
        else:
            vec = TfidfVectorizer(
                token_pattern=r"\S+",
                lowercase=False,
                dtype=np.float32,
            )
        mat = vec.fit_transform(corpus).tocsr()
        field_matrices[field] = normalize(mat, norm="l2", copy=False).astype(np.float32)

    weighted = [weights[f] * field_matrices[f] for f in weights]
    combined = sparse.hstack(weighted, format="csr").astype(np.float32)
    combined = normalize(combined, norm="l2", copy=False).astype(np.float32)
    return combined, field_matrices


def save_tfidf_features(
    combined: sparse.csr_matrix,
    field_matrices: dict[str, sparse.csr_matrix],
    models_dir: Path = config.MODELS_DIR,
) -> None:
    """Save combined TF-IDF matrix and per-field matrices to disk."""
    models_dir.mkdir(parents=True, exist_ok=True)
    fields_dir = models_dir / "tfidf_fields"
    fields_dir.mkdir(parents=True, exist_ok=True)

    sparse.save_npz(models_dir / "tfidf_matrix.npz", combined)
    for field, mat in field_matrices.items():
        sparse.save_npz(fields_dir / f"{field}.npz", mat)


def load_tfidf_matrix(models_dir: Path = config.MODELS_DIR) -> sparse.csr_matrix:
    """Load combined L2-normalised TF-IDF matrix."""
    return sparse.load_npz(models_dir / "tfidf_matrix.npz").tocsr()
