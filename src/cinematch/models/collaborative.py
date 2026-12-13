"""Collaborative filtering models: Item-Item CF and SVD (Surprise or scipy fallback)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.preprocessing import normalize

from cinematch import config

if not os.access(Path.home(), os.W_OK):
    os.environ.setdefault("SURPRISE_DATA_FOLDER", "/tmp/surprise_data")

try:
    from surprise import Dataset, Reader
    from surprise import SVD as _SurpriseSVD

    HAS_SURPRISE = True
except Exception:
    HAS_SURPRISE = False


class ItemItemCF:
    """Mean-centred sparse item-item collaborative filtering with on-demand similarity."""

    def __init__(self, k: int = config.ITEM_KNN_K) -> None:
        self.k = k
        self.n_items: int = 0
        self.global_mean: float = 3.5
        self.item_means: np.ndarray = np.array([], dtype=np.float32)
        self.user_means: dict[int, float] = {}
        self.user_rated: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.norm_item_user: sparse.csr_matrix = sparse.csr_matrix((0, 0), dtype=np.float32)
        self.item_has_cf: np.ndarray = np.array([], dtype=bool)

    def fit(self, ratings: pd.DataFrame, n_items: int) -> "ItemItemCF":
        """Build mean-centred sparse item-user matrix from ``ratings``."""
        self.n_items = int(n_items)
        self.global_mean = float(ratings["rating"].mean()) if len(ratings) else 3.5

        item_stats = ratings.groupby("idx")["rating"].mean()
        self.item_means = np.full(self.n_items, self.global_mean, dtype=np.float32)
        self.item_means[item_stats.index.to_numpy(dtype=int)] = item_stats.to_numpy(dtype=np.float32)

        user_mean_series = ratings.groupby("userId")["rating"].mean()
        self.user_means = {int(u): float(m) for u, m in user_mean_series.items()}

        users = sorted(self.user_means.keys())
        user_to_col = {u: c for c, u in enumerate(users)}
        cols = ratings["userId"].map(user_to_col).to_numpy(dtype=np.int32)
        rows = ratings["idx"].to_numpy(dtype=np.int32)
        centered = (
            ratings["rating"].to_numpy(dtype=np.float32)
            - ratings["userId"].map(self.user_means).to_numpy(dtype=np.float32)
        )
        # Keep tiny non-zero entries if a user gave identical ratings so item support is tracked
        mat = sparse.csr_matrix((centered, (rows, cols)), shape=(self.n_items, len(users)), dtype=np.float32)
        self.norm_item_user = normalize(mat, norm="l2", axis=1, copy=False).astype(np.float32)

        counts = np.bincount(rows, minlength=self.n_items)
        self.item_has_cf = counts > 0

        self.user_rated = {}
        for uid, grp in ratings.groupby("userId"):
            u_int = int(uid)
            idxs = grp["idx"].to_numpy(dtype=np.int32)
            vals = grp["rating"].to_numpy(dtype=np.float32)
            self.user_rated[u_int] = (idxs, vals)
        return self

    def sim_vector(self, idx: int) -> np.ndarray:
        """Return (N,) cosine similarity between item ``idx`` and all items."""
        row = self.norm_item_user.getrow(idx)
        return (self.norm_item_user @ row.T).toarray().ravel().astype(np.float32)

    def _score_from_arrays(
        self,
        rated_idxs: np.ndarray,
        rated_vals: np.ndarray,
        baseline: float,
        shrinkage: float = 0.0,
    ) -> np.ndarray:
        if len(rated_idxs) == 0:
            return np.full(self.n_items, baseline, dtype=np.float32)

        mean_r = float(np.mean(rated_vals))
        diffs = rated_vals - mean_r
        uniform = bool(np.allclose(diffs, 0.0))
        if uniform:
            diffs = rated_vals - 2.5
            anchor = 2.5
        else:
            anchor = mean_r

        sub = self.norm_item_user[rated_idxs]
        sims = np.maximum((self.norm_item_user @ sub.T).toarray(), 0.0)
        if sims.shape[1] > self.k:
            kth = np.partition(sims, -self.k, axis=1)[:, -self.k : -self.k + 1]
            sims = np.where(sims >= kth, sims, 0.0)

        denom = sims.sum(axis=1)
        numer = sims @ diffs
        if shrinkage > 0.0:
            preds = anchor + numer / (denom + shrinkage)
        else:
            preds = np.where(denom > 1e-9, anchor + numer / np.maximum(denom, 1e-9), baseline)
        return np.clip(preds, 0.5, 5.0).astype(np.float32)

    def score_from_ratings(self, ratings_dict: dict[int, float]) -> np.ndarray:
        """Compute (N,) CF scores for a temporary/cold-start user dict ``{idx: rating}``."""
        if not ratings_dict:
            return np.full(self.n_items, self.global_mean, dtype=np.float32)
        idxs = np.array(list(ratings_dict.keys()), dtype=np.int32)
        vals = np.array(list(ratings_dict.values()), dtype=np.float32)
        return self._score_from_arrays(idxs, vals, float(np.mean(vals)), shrinkage=1.0)

    def predict(self, user_id: int, idx: int) -> float:
        """Predict rating for ``(user_id, idx)`` with item->user->global fallback."""
        item_known = 0 <= idx < self.n_items and bool(self.item_has_cf[idx])
        if user_id not in self.user_rated or not item_known:
            if item_known:
                return float(self.item_means[idx])
            return float(self.user_means.get(user_id, self.global_mean))

        rated_idxs, rated_vals = self.user_rated[user_id]
        user_mean = self.user_means[user_id]
        row = self.norm_item_user.getrow(idx)
        sims = np.maximum((self.norm_item_user[rated_idxs] @ row.T).toarray().ravel(), 0.0)
        if len(sims) > self.k:
            top_pos = np.argpartition(-sims, self.k)[: self.k]
            sims = sims[top_pos]
            vals = rated_vals[top_pos]
        else:
            vals = rated_vals

        mask = sims > 0
        if not np.any(mask):
            return float(user_mean)
        denom = float(np.sum(sims[mask]))
        pred = user_mean + float(np.dot(sims[mask], vals[mask] - user_mean) / denom)
        return float(np.clip(pred, 0.5, 5.0))

    def predict_user(self, user_id: int) -> np.ndarray:
        """Return (N,) predicted ratings for all catalog items for ``user_id``."""
        if user_id not in self.user_rated:
            return self.item_means.copy()
        rated_idxs, rated_vals = self.user_rated[user_id]
        return self._score_from_arrays(rated_idxs, rated_vals, self.user_means[user_id], shrinkage=5.0)


class BiasedSVD:
    """Fallback matrix factorization using scipy.sparse.linalg.svds with user/item biases."""

    def __init__(self, n_factors: int = config.SVD_FACTORS, reg: float = 10.0) -> None:
        self.n_factors = n_factors
        self.reg = reg
        self.global_mean: float = 3.5
        self.user_biases: dict[int, float] = {}
        self.item_biases: np.ndarray = np.array([], dtype=np.float32)
        self.user_factors: dict[int, np.ndarray] = {}
        self.item_factors: np.ndarray = np.array([], dtype=np.float32)

    def fit(self, ratings: pd.DataFrame, n_items: int) -> "BiasedSVD":
        """Fit biased truncated SVD on residual ratings."""
        self.global_mean = float(ratings["rating"].mean()) if len(ratings) else 3.5
        users = sorted(ratings["userId"].unique().tolist())
        u_map = {int(u): idx for idx, u in enumerate(users)}

        r_vals = ratings["rating"].to_numpy(dtype=np.float64)
        u_idx = ratings["userId"].map(u_map).to_numpy(dtype=np.int32)
        i_idx = ratings["idx"].to_numpy(dtype=np.int32)

        item_counts = np.bincount(i_idx, minlength=n_items).astype(np.float64)
        item_sums = np.bincount(i_idx, weights=r_vals - self.global_mean, minlength=n_items)
        bi = item_sums / (item_counts + self.reg)

        u_counts = np.bincount(u_idx, minlength=len(users)).astype(np.float64)
        u_sums = np.bincount(u_idx, weights=r_vals - self.global_mean - bi[i_idx], minlength=len(users))
        bu = u_sums / (u_counts + self.reg)

        residuals = r_vals - self.global_mean - bu[u_idx] - bi[i_idx]
        mat = sparse.csr_matrix((residuals, (u_idx, i_idx)), shape=(len(users), n_items), dtype=np.float64)

        k = min(self.n_factors, min(mat.shape) - 1)
        if k >= 1:
            u_mat, s_vals, vt_mat = svds(mat, k=k)
            sqrt_s = np.sqrt(s_vals)
            p_mat = (u_mat * sqrt_s).astype(np.float32)
            q_mat = (vt_mat.T * sqrt_s).astype(np.float32)
        else:
            p_mat = np.zeros((len(users), 1), dtype=np.float32)
            q_mat = np.zeros((n_items, 1), dtype=np.float32)

        self.item_biases = bi.astype(np.float32)
        self.item_factors = q_mat
        self.user_biases = {u: float(bu[pos]) for u, pos in u_map.items()}
        self.user_factors = {u: p_mat[pos] for u, pos in u_map.items()}
        return self


class SVDModel:
    """Unified SVD wrapper using scikit-surprise (or BiasedSVD fallback) with vectorised inference."""

    def __init__(
        self,
        n_factors: int = config.SVD_FACTORS,
        seed: int = config.SEED,
        force_fallback: bool = False,
    ) -> None:
        self.n_factors = n_factors
        self.seed = seed
        self.force_fallback = force_fallback
        self.backend: str = "surprise" if (HAS_SURPRISE and not force_fallback) else "scipy"
        self.n_items: int = 0
        self.global_mean: float = 3.5
        self.item_means: np.ndarray = np.array([], dtype=np.float32)
        self.user_means: dict[int, float] = {}
        self.seen_items: np.ndarray = np.array([], dtype=bool)
        self.item_biases: np.ndarray = np.array([], dtype=np.float32)
        self.item_factors: np.ndarray = np.array([], dtype=np.float32)
        self.user_biases: dict[int, float] = {}
        self.user_factors: dict[int, np.ndarray] = {}

    def fit(self, ratings: pd.DataFrame, n_items: int) -> "SVDModel":
        """Fit SVD on ``ratings`` and extract latent matrices for fast scoring."""
        self.n_items = int(n_items)
        self.global_mean = float(ratings["rating"].mean()) if len(ratings) else 3.5

        item_stats = ratings.groupby("idx")["rating"].mean()
        self.item_means = np.full(self.n_items, self.global_mean, dtype=np.float32)
        self.item_means[item_stats.index.to_numpy(dtype=int)] = item_stats.to_numpy(dtype=np.float32)
        self.seen_items = np.zeros(self.n_items, dtype=bool)
        self.seen_items[item_stats.index.to_numpy(dtype=int)] = True
        self.user_means = {int(u): float(m) for u, m in ratings.groupby("userId")["rating"].mean().items()}

        if HAS_SURPRISE and not self.force_fallback:
            self.backend = "surprise"
            self._fit_surprise(ratings)
        else:
            self.backend = "scipy"
            fb = BiasedSVD(n_factors=self.n_factors).fit(ratings, self.n_items)
            self.item_biases = fb.item_biases
            self.item_factors = fb.item_factors
            self.user_biases = fb.user_biases
            self.user_factors = fb.user_factors
        return self

    def _fit_surprise(self, ratings: pd.DataFrame) -> None:
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(ratings[["userId", "idx", "rating"]], reader)
        trainset = data.build_full_trainset()
        algo = _SurpriseSVD(n_factors=self.n_factors, random_state=self.seed)
        algo.fit(trainset)

        self.global_mean = float(trainset.global_mean)
        self.item_biases = np.zeros(self.n_items, dtype=np.float32)
        self.item_factors = np.zeros((self.n_items, self.n_factors), dtype=np.float32)
        for raw_iid, inner_i in trainset._raw2inner_id_items.items():
            idx = int(raw_iid)
            self.item_biases[idx] = float(algo.bi[inner_i])
            self.item_factors[idx] = algo.qi[inner_i].astype(np.float32)

        self.user_biases = {}
        self.user_factors = {}
        for raw_uid, inner_u in trainset._raw2inner_id_users.items():
            uid = int(raw_uid)
            self.user_biases[uid] = float(algo.bu[inner_u])
            self.user_factors[uid] = algo.pu[inner_u].astype(np.float32)

    def is_fallback_pair(self, user_id: int, idx: int) -> bool:
        """Return True if either user or item was unseen in training data."""
        return (user_id not in self.user_factors) or not (0 <= idx < self.n_items and self.seen_items[idx])

    def predict(self, user_id: int, idx: int) -> float:
        """Predict rating for ``(user_id, idx)`` with item->user->global fallback."""
        item_ok = 0 <= idx < self.n_items and bool(self.seen_items[idx])
        if user_id not in self.user_factors or not item_ok:
            if item_ok:
                return float(self.item_means[idx])
            return float(self.user_means.get(user_id, self.global_mean))

        est = (
            self.global_mean
            + self.user_biases[user_id]
            + float(self.item_biases[idx])
            + float(np.dot(self.user_factors[user_id], self.item_factors[idx]))
        )
        return float(np.clip(est, 0.5, 5.0))

    def predict_user(self, user_id: int) -> np.ndarray:
        """Return (N,) predicted ratings across all catalog items for ``user_id``."""
        if user_id not in self.user_factors:
            return self.item_means.copy()
        bu = self.user_biases[user_id]
        pu = self.user_factors[user_id]
        scores = self.global_mean + bu + self.item_biases + (self.item_factors @ pu)
        scores = np.where(self.seen_items, scores, self.user_means.get(user_id, self.global_mean))
        return np.clip(scores, 0.5, 5.0).astype(np.float32)
