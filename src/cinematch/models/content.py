"""Content-based recommendation model using sparse TF-IDF cosine similarity."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from cinematch import config


class ContentModel:
    """On-demand sparse cosine similarity recommender over L2-normalised TF-IDF rows."""

    def __init__(self, tfidf_matrix: sparse.csr_matrix) -> None:
        self.matrix = tfidf_matrix.tocsr().astype(np.float32)
        self.n_items = self.matrix.shape[0]

    def sim_vector(self, idx: int) -> np.ndarray:
        """Compute cosine similarity between item ``idx`` and all items in O(nnz)."""
        row = self.matrix.getrow(idx)
        sims = (self.matrix @ row.T).toarray().ravel()
        return sims.astype(np.float32)

    def similar_to(
        self, idx: int, k: int = 10, exclude: set[int] | None = None
    ) -> list[tuple[int, float]]:
        """Return top-k most similar items to ``idx``, excluding ``idx`` and ``exclude``."""
        sims = self.sim_vector(idx)
        blocked = set(exclude) if exclude else set()
        blocked.add(idx)
        order = np.argsort(-sims)
        results: list[tuple[int, float]] = []
        for cand in order:
            cand_int = int(cand)
            if cand_int in blocked:
                continue
            results.append((cand_int, float(sims[cand_int])))
            if len(results) >= k:
                break
        return results

    def build_user_profile(
        self, item_idxs: np.ndarray, ratings: np.ndarray
    ) -> np.ndarray:
        """Build L2-normalised user profile vector from rated items."""
        if len(item_idxs) == 0:
            return np.zeros(self.matrix.shape[1], dtype=np.float32)
        mean_r = float(np.mean(ratings))
        weights = ratings - mean_r
        if np.all(weights <= 0):
            weights = ratings.astype(np.float32)
        else:
            weights = np.clip(weights, 0.1, None).astype(np.float32)
        sub = self.matrix[item_idxs]
        profile = np.asarray(sub.T @ weights).ravel().astype(np.float32)
        norm = float(np.linalg.norm(profile))
        return profile / norm if norm > 1e-9 else profile

    def score_profile(self, profile_vec: np.ndarray | sparse.spmatrix) -> np.ndarray:
        """Score all catalog items by cosine similarity to ``profile_vec``."""
        if sparse.issparse(profile_vec):
            vec = profile_vec.toarray().ravel().astype(np.float32)
        else:
            vec = np.asarray(profile_vec, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-9:
            return np.zeros(self.n_items, dtype=np.float32)
        vec = vec / norm
        return np.asarray(self.matrix @ vec).ravel().astype(np.float32)

    def predict_from_history(
        self,
        item_idx: int,
        rated_idxs: np.ndarray,
        rated_vals: np.ndarray,
        fallback: float,
        k: int = config.ITEM_KNN_K,
    ) -> float:
        """Similarity-weighted rating prediction from a user's rated history."""
        if len(rated_idxs) == 0:
            return fallback
        row = self.matrix.getrow(item_idx)
        sims = np.asarray((self.matrix[rated_idxs] @ row.T).toarray()).ravel()
        if len(sims) > k:
            top_k_pos = np.argpartition(-sims, k)[:k]
            sims = sims[top_k_pos]
            vals = rated_vals[top_k_pos]
        else:
            vals = rated_vals
        mask = sims > 0
        if not np.any(mask):
            return fallback
        weights = sims[mask]
        denom = float(np.sum(weights))
        if denom <= 1e-9:
            return fallback
        pred = float(np.dot(weights, vals[mask]) / denom)
        return float(np.clip(pred, 0.5, 5.0))
