"""Sentence-BERT semantic search over movie descriptions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cinematch import config


def build_movie_texts(movies: pd.DataFrame) -> list[str]:
    """Format catalog texts for Sentence-BERT encoding."""
    texts: list[str] = []
    for row in movies.itertuples(index=False):
        title = str(row.title or "").strip()
        tagline = str(row.tagline or "").strip()
        overview = str(row.overview or "").strip()
        if len(overview) < 20 and tagline:
            body = f"{tagline} {overview}".strip()
        elif tagline:
            body = f"{title}. {tagline} {overview}".strip()
        elif overview:
            body = f"{title}. {overview}".strip()
        else:
            body = title
        texts.append(body)
    return texts


class SemanticSearch:
    """Lazy-loading Sentence-BERT semantic search index."""

    def __init__(
        self,
        embeddings: np.ndarray,
        model_name: str = config.SBERT_MODEL,
        encoder: Any | None = None,
    ) -> None:
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.model_name = model_name
        self._encoder = encoder

    def _get_encoder(self) -> Any:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.model_name, device="cpu")
        return self._encoder

    @classmethod
    def build_and_save(
        cls,
        movies: pd.DataFrame,
        output_path: Path = config.MODELS_DIR / "sbert_embeddings.npy",
        model_name: str = config.SBERT_MODEL,
        batch_size: int = 64,
    ) -> "SemanticSearch":
        """Encode movie texts on CPU, save float32 L2-normalised embeddings, and return index."""
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(model_name, device="cpu")
        texts = build_movie_texts(movies)
        emb = encoder.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        emb_f32 = np.asarray(emb, dtype=np.float32)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, emb_f32)
        return cls(embeddings=emb_f32, model_name=model_name, encoder=encoder)

    @classmethod
    def load(
        cls,
        embeddings_path: Path = config.MODELS_DIR / "sbert_embeddings.npy",
        model_name: str = config.SBERT_MODEL,
    ) -> "SemanticSearch":
        """Load precomputed embeddings without loading the transformer weights yet."""
        emb = np.load(embeddings_path).astype(np.float32)
        return cls(embeddings=emb, model_name=model_name, encoder=None)

    def score_all(self, text: str) -> np.ndarray:
        """Return (N,) cosine similarity scores between ``text`` and all movies."""
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Please enter a movie description to search.")
        encoder = self._get_encoder()
        q_vec = encoder.encode([cleaned], normalize_embeddings=True)
        q_vec = np.asarray(q_vec, dtype=np.float32).ravel()
        return (self.embeddings @ q_vec).astype(np.float32)

    def query(self, text: str, k: int = 10) -> list[tuple[int, float]]:
        """Return top-k ``(idx, score)`` matches for natural-language ``text``."""
        scores = self.score_all(text)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order]
