"""IMDb-style weighted popularity baseline model."""

from __future__ import annotations

import numpy as np
import pandas as pd


class PopularityModel:
    """Weighted-rating popularity baseline fitted strictly on provided ratings."""

    def __init__(self, quantile: float = 80.0) -> None:
        self.quantile = quantile
        self.n_items: int = 0
        self.global_mean: float = 0.0
        self.m: float = 1.0
        self.scores: np.ndarray = np.array([], dtype=np.float32)

    def fit(self, ratings: pd.DataFrame, n_items: int) -> "PopularityModel":
        """Compute WR = v/(v+m)*R + m/(v+m)*C from the given ratings DataFrame."""
        self.n_items = int(n_items)
        self.global_mean = float(ratings["rating"].mean()) if len(ratings) else 3.5

        counts = np.zeros(self.n_items, dtype=np.float64)
        sums = np.zeros(self.n_items, dtype=np.float64)
        grouped = ratings.groupby("idx")["rating"].agg(["count", "sum"])
        idxs = grouped.index.to_numpy(dtype=int)
        counts[idxs] = grouped["count"].to_numpy(dtype=np.float64)
        sums[idxs] = grouped["sum"].to_numpy(dtype=np.float64)

        nonzero = counts[counts > 0]
        self.m = float(np.percentile(nonzero, self.quantile)) if len(nonzero) else 1.0
        self.m = max(self.m, 1.0)

        means = np.where(counts > 0, sums / np.maximum(counts, 1.0), self.global_mean)
        wr = (counts / (counts + self.m)) * means + (self.m / (counts + self.m)) * self.global_mean
        self.scores = wr.astype(np.float32)
        return self

    def predict(self, user_id: int, idx: int) -> float:
        """Predict rating for (user_id, idx) using shrunk item mean."""
        if 0 <= idx < self.n_items:
            return float(self.scores[idx])
        return self.global_mean

    def predict_user(self, user_id: int) -> np.ndarray:
        """Return (N,) popularity scores for all catalog items."""
        return self.scores.copy()

    def top_k(
        self, k: int = 10, exclude: set[int] | None = None
    ) -> list[tuple[int, float]]:
        """Return top-k (idx, score) pairs sorted descending."""
        order = np.argsort(-self.scores)
        excluded = exclude or set()
        results: list[tuple[int, float]] = []
        for idx in order:
            idx_int = int(idx)
            if idx_int in excluded:
                continue
            results.append((idx_int, float(self.scores[idx_int])))
            if len(results) >= k:
                break
        return results
