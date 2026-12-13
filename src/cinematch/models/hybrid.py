"""Hybrid recommender blending normalised content and collaborative scores."""

from __future__ import annotations

import numpy as np

from cinematch import config


def min_max_norm(scores: np.ndarray) -> np.ndarray:
    """Min-max normalise a 1D score array to [0, 1]."""
    arr = np.asarray(scores, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    span = hi - lo
    if span <= 1e-9:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / span).astype(np.float32)


class HybridModel:
    """Weighted blend of normalised content and collaborative filtering scores."""

    def __init__(self, alpha: float = config.DEFAULT_ALPHA) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = float(alpha)

    def score(
        self,
        content_scores: np.ndarray,
        collab_scores: np.ndarray,
        alpha: float | None = None,
        has_cf_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Blend normalised content and collaborative scores with weight ``alpha``."""
        a = self.alpha if alpha is None else float(alpha)
        c_norm = min_max_norm(content_scores)
        cf_norm = min_max_norm(collab_scores)
        blended = (a * c_norm + (1.0 - a) * cf_norm).astype(np.float32)
        if has_cf_mask is not None and 0.0 < a < 1.0:
            blended = np.where(has_cf_mask, blended, c_norm)
        return blended

    def predict_rating(
        self,
        content_rating: float,
        collab_rating: float,
        alpha: float | None = None,
    ) -> float:
        """Blend content kNN rating prediction and SVD rating prediction."""
        a = self.alpha if alpha is None else float(alpha)
        return float(np.clip(a * content_rating + (1.0 - a) * collab_rating, 0.5, 5.0))
