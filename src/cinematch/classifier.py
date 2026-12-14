"""Supervised binary classifier predicting whether a user will like a movie (rating >= 4.0)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cinematch import config
from cinematch.models.collaborative import ItemItemCF, SVDModel


@dataclass
class LikeClassifierBundle:
    """Serialised SESSION like-probability classifier and fitting-set movie priors."""

    model: Any
    threshold: float
    variant: str
    feature_names: list[str]
    genres_vocab: list[str]
    movie_sum: np.ndarray
    movie_cnt: np.ndarray
    global_mean: float
    global_liked_ratio: float
    median_year: float
    model_name: str
    build_date: str


def extract_genres_vocab(movies: pd.DataFrame) -> list[str]:
    """Return sorted list of distinct genres present in the movie catalog."""
    vocab = sorted({str(g) for gs in movies["genres"] for g in (gs or []) if str(g).strip()})
    return vocab


def _build_movie_genre_matrix(movies: pd.DataFrame, genres_vocab: list[str]) -> np.ndarray:
    g_to_col = {g: j for j, g in enumerate(genres_vocab)}
    mat = np.zeros((len(movies), len(genres_vocab)), dtype=np.float32)
    for idx, gs in enumerate(movies["genres"]):
        for g in gs or []:
            col = g_to_col.get(str(g))
            if col is not None:
                mat[idx, col] = 1.0
    return mat


def _compute_loo_content_sim(
    df: pd.DataFrame,
    tfidf_matrix: sparse.csr_matrix,
    fit_df: pd.DataFrame,
    is_fit: bool,
) -> np.ndarray:
    """Compute cosine similarity between user's liked-movie TF-IDF profile and each row's movie."""
    liked_fit = fit_df[fit_df["rating"] >= config.LIKED_RATING_THRESHOLD]
    if liked_fit.empty:
        return np.zeros(len(df), dtype=np.float32)

    user_vecs: dict[int, np.ndarray] = {}
    user_norm2: dict[int, float] = {}
    for uid, grp in liked_fit.groupby("userId"):
        idxs = grp["idx"].to_numpy(dtype=np.int32)
        weights = (grp["rating"].to_numpy(dtype=np.float32) - 3.0).clip(min=0.5)
        vec = np.asarray(tfidf_matrix[idxs].T @ weights).ravel().astype(np.float32)
        user_vecs[int(uid)] = vec
        user_norm2[int(uid)] = float(np.dot(vec, vec))

    row_norms2 = np.asarray(tfidf_matrix.power(2).sum(axis=1)).ravel().astype(np.float32)
    sims = np.zeros(len(df), dtype=np.float32)
    for pos, row in enumerate(df.itertuples(index=False)):
        uid = int(row.userId)
        idx = int(row.idx)
        vec = user_vecs.get(uid)
        if vec is None:
            continue
        m_norm2 = float(row_norms2[idx])
        if m_norm2 <= 1e-12:
            continue
        m_row = tfidf_matrix.getrow(idx)
        dot_val = float(m_row.dot(vec)[0])
        norm2 = user_norm2[uid]
        if is_fit and float(row.rating) >= config.LIKED_RATING_THRESHOLD:
            w = max(float(row.rating) - 3.0, 0.5)
            dot_val -= w * m_norm2
            norm2 = max(norm2 - 2.0 * w * float(m_row.dot(vec)[0]) + (w * w) * m_norm2, 0.0)
        denom = float(np.sqrt(norm2 * m_norm2))
        sims[pos] = float(dot_val / denom) if denom > 1e-9 else 0.0
    return sims


def _batch_predict_cf(cf_model: ItemItemCF, df: pd.DataFrame) -> np.ndarray:
    """Vectorized equivalent of ``cf_model.predict(u, i)`` grouped by userId."""
    out = np.empty(len(df), dtype=np.float32)
    u_arr = df["userId"].to_numpy(dtype=int)
    i_arr = df["idx"].to_numpy(dtype=int)
    for uid, pos_idxs in df.groupby("userId", sort=False).groups.items():
        pos = np.fromiter(pos_idxs, dtype=int)
        # Convert label indices to positional indices inside df
        u_int = int(uid)
        t_items = i_arr[pos]
        if u_int not in cf_model.user_rated:
            out[pos] = np.where(cf_model.item_has_cf[t_items], cf_model.item_means[t_items], cf_model.global_mean)
            continue
        rated_idxs, rated_vals = cf_model.user_rated[u_int]
        user_mean = cf_model.user_means[u_int]
        sims = np.maximum((cf_model.norm_item_user[t_items] @ cf_model.norm_item_user[rated_idxs].T).toarray(), 0.0)
        if sims.shape[1] > cf_model.k:
            kth = np.partition(sims, -cf_model.k, axis=1)[:, -cf_model.k : -cf_model.k + 1]
            sims = np.where(sims >= kth, sims, 0.0)
        denom = sims.sum(axis=1)
        numer = sims @ (rated_vals - user_mean)
        preds = np.where(denom > 1e-9, user_mean + numer / np.maximum(denom, 1e-9), user_mean)
        preds = np.where(cf_model.item_has_cf[t_items], preds, user_mean)
        out[pos] = np.clip(preds, 0.5, 5.0).astype(np.float32)
    return out


def _compute_oof_model_preds(
    fit_df: pd.DataFrame,
    eval_df: pd.DataFrame | None,
    n_items: int,
    include_svd: bool,
    n_folds: int = config.CLASSIFIER_CV_FOLDS,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Compute leak-free 5-fold OOF CF/SVD predictions on fit_df and full-fit preds on eval_df."""
    n_fit = len(fit_df)
    fit_reset = fit_df.reset_index(drop=True)
    oof_cf = np.zeros(n_fit, dtype=np.float32)
    oof_svd = np.zeros(n_fit, dtype=np.float32) if include_svd else None

    if n_fit >= n_folds:
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=config.SEED)
        for tr_pos, va_pos in kf.split(np.arange(n_fit)):
            tr_sub = fit_reset.iloc[tr_pos]
            va_sub = fit_reset.iloc[va_pos].reset_index(drop=True)
            cf_fold = ItemItemCF(k=config.ITEM_KNN_K).fit(tr_sub, n_items)
            oof_cf[va_pos] = _batch_predict_cf(cf_fold, va_sub)
            if include_svd and oof_svd is not None:
                svd_fold = SVDModel(n_factors=config.SVD_FACTORS, seed=config.SEED).fit(tr_sub, n_items)
                oof_svd[va_pos] = [svd_fold.predict(int(r.userId), int(r.idx)) for r in va_sub.itertuples(index=False)]
    else:
        g_mean = float(fit_reset["rating"].mean()) if n_fit else 3.5
        oof_cf.fill(g_mean)
        if oof_svd is not None:
            oof_svd.fill(g_mean)

    if eval_df is None:
        return oof_cf, oof_svd, None, None

    eval_reset = eval_df.reset_index(drop=True)
    cf_full = ItemItemCF(k=config.ITEM_KNN_K).fit(fit_reset, n_items)
    eval_cf = _batch_predict_cf(cf_full, eval_reset)
    eval_svd = None
    if include_svd:
        svd_full = SVDModel(n_factors=config.SVD_FACTORS, seed=config.SEED).fit(fit_reset, n_items)
        eval_svd = np.array([svd_full.predict(int(r.userId), int(r.idx)) for r in eval_reset.itertuples(index=False)], dtype=np.float32)
    return oof_cf, oof_svd, eval_cf, eval_svd


def _assemble_feature_frame(
    df: pd.DataFrame,
    fit_df: pd.DataFrame,
    movies: pd.DataFrame,
    genre_mat: np.ndarray,
    genres_vocab: list[str],
    tfidf_matrix: sparse.csr_matrix,
    cf_scores: np.ndarray,
    svd_scores: np.ndarray | None,
    is_fit: bool,
) -> pd.DataFrame:
    """Assemble strictly leak-free movie, user, and model-derived features."""
    n_items = len(movies)
    m_shrink = config.CLASSIFIER_SHRINKAGE_M
    global_sum = float(fit_df["rating"].sum())
    global_cnt = int(len(fit_df))
    global_mean = global_sum / max(global_cnt, 1)
    global_liked = float((fit_df["rating"] >= config.LIKED_RATING_THRESHOLD).mean())

    m_sum = np.bincount(fit_df["idx"].to_numpy(dtype=int), weights=fit_df["rating"].to_numpy(dtype=float), minlength=n_items)
    m_cnt = np.bincount(fit_df["idx"].to_numpy(dtype=int), minlength=n_items)

    u_grp = fit_df.groupby("userId").agg(
        u_sum=("rating", "sum"),
        u_cnt=("rating", "count"),
        u_liked=("rating", lambda s: float((s >= config.LIKED_RATING_THRESHOLD).sum())),
    )
    u_sum_map = u_grp["u_sum"].to_dict()
    u_cnt_map = u_grp["u_cnt"].to_dict()
    u_liked_map = u_grp["u_liked"].to_dict()

    years_series = movies["year"].astype("float64")
    median_year = float(years_series.median())
    years_arr = years_series.fillna(median_year).to_numpy(dtype=np.float32)

    idx_arr = df["idx"].to_numpy(dtype=int)
    uid_arr = df["userId"].to_numpy(dtype=int)
    rat_arr = df["rating"].to_numpy(dtype=float)

    row_m_sum = m_sum[idx_arr].copy()
    row_m_cnt = m_cnt[idx_arr].astype(np.float64).copy()
    row_g_mean = np.full(len(df), global_mean, dtype=np.float64)
    row_g_liked = np.full(len(df), global_liked, dtype=np.float64)
    if is_fit:
        row_m_sum -= rat_arr
        row_m_cnt -= 1.0
        row_g_mean = (global_sum - rat_arr) / max(global_cnt - 1, 1)
        row_g_liked = (float((fit_df["rating"] >= config.LIKED_RATING_THRESHOLD).sum()) - (rat_arr >= config.LIKED_RATING_THRESHOLD)) / max(global_cnt - 1, 1)

    movie_shrunk = ((row_m_sum + m_shrink * row_g_mean) / (row_m_cnt + m_shrink)).astype(np.float32)
    movie_log_cnt = np.log1p(np.maximum(row_m_cnt, 0.0)).astype(np.float32)

    u_mean = np.zeros(len(df), dtype=np.float32)
    u_log_cnt = np.zeros(len(df), dtype=np.float32)
    u_liked_ratio = np.zeros(len(df), dtype=np.float32)
    u_known = np.zeros(len(df), dtype=np.float32)

    for pos, (uid, r_val, gm, gl) in enumerate(zip(uid_arr, rat_arr, row_g_mean, row_g_liked)):
        cnt = int(u_cnt_map.get(int(uid), 0))
        usum = float(u_sum_map.get(int(uid), 0.0))
        ulik = float(u_liked_map.get(int(uid), 0.0))
        if is_fit and cnt > 0:
            cnt -= 1
            usum -= r_val
            ulik -= float(r_val >= config.LIKED_RATING_THRESHOLD)
        if cnt > 0:
            u_mean[pos] = usum / cnt
            u_log_cnt[pos] = np.log1p(cnt)
            u_liked_ratio[pos] = ulik / cnt
            u_known[pos] = 1.0
        else:
            u_mean[pos] = gm
            u_log_cnt[pos] = 0.0
            u_liked_ratio[pos] = gl
            u_known[pos] = 0.0

    content_sim = _compute_loo_content_sim(df, tfidf_matrix, fit_df, is_fit=is_fit)

    data: dict[str, np.ndarray] = {
        "movie_shrunk_mean": movie_shrunk,
        "movie_log_count": movie_log_cnt,
        "release_year": years_arr[idx_arr],
        "user_mean": u_mean,
        "user_log_count": u_log_cnt,
        "user_liked_ratio": u_liked_ratio,
        "user_known": u_known,
        "item_cf_score": cf_scores.astype(np.float32),
        "content_sim": content_sim.astype(np.float32),
    }
    if svd_scores is not None:
        data["svd_pred"] = svd_scores.astype(np.float32)

    feat_df = pd.DataFrame(data)
    g_df = pd.DataFrame(genre_mat[idx_arr], columns=[f"genre_{g}" for g in genres_vocab])
    return pd.concat([feat_df, g_df], axis=1)


def build_features(
    fit_df: pd.DataFrame,
    eval_df: pd.DataFrame | None,
    movies: pd.DataFrame,
    tfidf_matrix: sparse.csr_matrix,
    include_svd: bool = True,
    n_folds: int = config.CLASSIFIER_CV_FOLDS,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame | None, np.ndarray | None, list[str]]:
    """Build leak-free FULL or SESSION classification features for fitting and optional evaluation."""
    genres_vocab = extract_genres_vocab(movies)
    genre_mat = _build_movie_genre_matrix(movies, genres_vocab)
    oof_cf, oof_svd, eval_cf, eval_svd = _compute_oof_model_preds(
        fit_df, eval_df, len(movies), include_svd=include_svd, n_folds=n_folds
    )
    x_fit = _assemble_feature_frame(
        fit_df, fit_df, movies, genre_mat, genres_vocab, tfidf_matrix, oof_cf, oof_svd, is_fit=True
    )
    y_fit = (fit_df["rating"].to_numpy() >= config.LIKED_RATING_THRESHOLD).astype(int)

    if eval_df is None or eval_cf is None:
        return x_fit, y_fit, None, None, genres_vocab

    x_eval = _assemble_feature_frame(
        eval_df, fit_df, movies, genre_mat, genres_vocab, tfidf_matrix, eval_cf, eval_svd, is_fit=False
    )
    y_eval = (eval_df["rating"].to_numpy() >= config.LIKED_RATING_THRESHOLD).astype(int)
    return x_fit, y_fit, x_eval, y_eval, genres_vocab


def build_candidate_models() -> dict[str, Any]:
    """Instantiate baseline and supervised classifier candidates (seed=42)."""
    return {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "LogReg": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=config.SEED))]),
        "LogReg (balanced)": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=config.SEED))]),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=20, n_jobs=2, random_state=config.SEED),
        "RandomForest (balanced)": RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_leaf=20, class_weight="balanced", n_jobs=2, random_state=config.SEED),
        "HistGBM": HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.08, random_state=config.SEED),
        "HistGBM (balanced)": HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.08, class_weight="balanced", random_state=config.SEED),
    }


def find_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Select probability threshold in [0.10, 0.90] maximising F1 on validation."""
    from sklearn.metrics import f1_score

    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.10, 0.90, 81):
        f1 = float(f1_score(y_true, (probs >= t).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return round(best_t, 2)


def calibrate_on_validation(fitted_model: Any, x_val: pd.DataFrame, y_val: np.ndarray) -> Any:
    """Calibrate a pre-fitted classifier using isotonic calibration on validation."""
    cal = CalibratedClassifierCV(FrozenEstimator(fitted_model), method="isotonic")
    cal.fit(x_val, y_val)
    return cal


def train_classifiers(
    x_train: pd.DataFrame, y_train: np.ndarray
) -> dict[str, Any]:
    """Fit all candidate classifiers on training features."""
    fitted: dict[str, Any] = {}
    for name, est in build_candidate_models().items():
        model = clone(est)
        model.fit(x_train, y_train)
        fitted[name] = model
    return fitted


def build_session_feature_row(
    bundle: LikeClassifierBundle,
    profile_ratings: dict[int, float],
    movie_idx: int,
    movies: pd.DataFrame,
    tfidf_matrix: sparse.csr_matrix,
    item_cf: ItemItemCF,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Construct a single SESSION feature row for ``(profile_ratings, movie_idx)``."""
    m_sum = float(bundle.movie_sum[movie_idx])
    m_cnt = float(bundle.movie_cnt[movie_idx])
    m_shrunk = float((m_sum + config.CLASSIFIER_SHRINKAGE_M * bundle.global_mean) / (m_cnt + config.CLASSIFIER_SHRINKAGE_M))

    yr = movies.iloc[movie_idx]["year"]
    rel_year = float(yr) if pd.notna(yr) else bundle.median_year

    if profile_ratings:
        vals = np.array(list(profile_ratings.values()), dtype=np.float32)
        u_mean = float(np.mean(vals))
        u_log_cnt = float(np.log1p(len(vals)))
        u_liked_ratio = float(np.mean(vals >= config.LIKED_RATING_THRESHOLD))
        u_known = 1.0
    else:
        u_mean = bundle.global_mean
        u_log_cnt = 0.0
        u_liked_ratio = bundle.global_liked_ratio
        u_known = 0.0

    cf_scores = item_cf.score_from_ratings(profile_ratings)
    cf_val = float(cf_scores[movie_idx])

    liked_items = [(int(i), float(r)) for i, r in profile_ratings.items() if r >= config.LIKED_RATING_THRESHOLD]
    if liked_items:
        idxs = np.array([i for i, _ in liked_items], dtype=np.int32)
        ws = np.array([max(r - 3.0, 0.5) for _, r in liked_items], dtype=np.float32)
        vec = np.asarray(tfidf_matrix[idxs].T @ ws).ravel().astype(np.float32)
        v_norm = float(np.linalg.norm(vec))
        m_row = tfidf_matrix.getrow(movie_idx)
        m_norm = float(np.sqrt(m_row.power(2).sum()))
        c_sim = float(m_row.dot(vec)[0] / (v_norm * m_norm)) if (v_norm > 1e-9 and m_norm > 1e-9) else 0.0
    else:
        c_sim = 0.0

    row_dict: dict[str, float] = {
        "movie_shrunk_mean": m_shrunk,
        "movie_log_count": float(np.log1p(m_cnt)),
        "release_year": rel_year,
        "user_mean": u_mean,
        "user_log_count": u_log_cnt,
        "user_liked_ratio": u_liked_ratio,
        "user_known": u_known,
        "item_cf_score": cf_val,
        "content_sim": c_sim,
    }
    movie_genres = set(movies.iloc[movie_idx]["genres"] or [])
    for g in bundle.genres_vocab:
        row_dict[f"genre_{g}"] = 1.0 if g in movie_genres else 0.0

    feat_df = pd.DataFrame([row_dict])[bundle.feature_names]
    return feat_df, row_dict


def explain_like(
    profile_ratings: dict[int, float],
    movie_idx: int,
    movies: pd.DataFrame,
    row_feats: dict[str, float],
    prob: float,
) -> list[str]:
    """Return top 3 plain-English positive/negative feature reasons for ``prob``."""
    positives: list[tuple[float, str]] = []
    negatives: list[tuple[float, str]] = []

    m_mean = row_feats["movie_shrunk_mean"]
    if m_mean >= 3.7:
        positives.append((m_mean - 3.5, f"This film averages {m_mean:.1f}/5 among viewers."))
    elif m_mean <= 3.2:
        negatives.append((3.5 - m_mean, f"This film has a modest viewer average ({m_mean:.1f}/5)."))

    # Genre affinity from the user's rated movies
    movie_genres = list(movies.iloc[movie_idx]["genres"] or [])
    for g in movie_genres:
        g_ratings = [r for idx, r in profile_ratings.items() if g in (movies.iloc[int(idx)]["genres"] or [])]
        if g_ratings:
            g_avg = float(np.mean(g_ratings))
            if g_avg >= 4.0:
                positives.append((g_avg - 3.5, f"You rate {g} highly (avg {g_avg:.1f}/5)."))
            elif g_avg <= 3.0:
                negatives.append((3.5 - g_avg, f"You tend to rate {g} lower (avg {g_avg:.1f}/5)."))

    c_sim = row_feats["content_sim"]
    if c_sim >= 0.12:
        positives.append((c_sim * 2.0, f"Strong metadata & theme match with movies you liked ({c_sim:.2f})."))
    elif c_sim <= 0.03 and profile_ratings:
        negatives.append((0.25, "Limited overlap in themes, cast, or director with your liked picks."))

    cf_val = row_feats["item_cf_score"]
    if cf_val >= 3.7:
        positives.append((cf_val - 3.5, f"Viewers with similar ratings score this {cf_val:.1f}/5."))
    elif cf_val <= 3.2:
        negatives.append((3.5 - cf_val, f"Similar-taste viewers rate this lower ({cf_val:.1f}/5)."))

    u_ratio = row_feats["user_liked_ratio"]
    if u_ratio >= 0.70:
        positives.append((0.2, f"You like most movies you rate ({int(round(u_ratio * 100))}% liked)."))
    elif u_ratio <= 0.40 and profile_ratings:
        negatives.append((0.2, f"You are selective ({int(round(u_ratio * 100))}% of your ratings are 4★+)."))

    positives.sort(key=lambda x: x[0], reverse=True)
    negatives.sort(key=lambda x: x[0], reverse=True)

    if prob >= config.LIKE_PROB_LIKELY:
        chosen = [txt for _, txt in positives[:2]] + [txt for _, txt in negatives[:1]]
    elif prob < config.LIKE_PROB_MAYBE:
        chosen = [txt for _, txt in negatives[:2]] + [txt for _, txt in positives[:1]]
    else:
        chosen = [txt for _, txt in positives[:2]] + [txt for _, txt in negatives[:1]]
        if not negatives and len(positives) > 2:
            chosen = [txt for _, txt in positives[:3]]

    if not chosen:
        chosen = [f"Estimated from your {len(profile_ratings)} rated movies and viewer consensus ({m_mean:.1f}/5)."]
    return chosen[:3]


def predict_like(
    bundle: LikeClassifierBundle,
    profile_ratings: dict[int, float],
    movie_idx: int,
    movies: pd.DataFrame,
    tfidf_matrix: sparse.csr_matrix,
    item_cf: ItemItemCF,
) -> tuple[float, list[str]]:
    """Predict calibrated probability that the user will like ``movie_idx`` and explain why."""
    x_row, row_dict = build_session_feature_row(
        bundle, profile_ratings, movie_idx, movies, tfidf_matrix, item_cf
    )
    prob = float(np.clip(bundle.model.predict_proba(x_row)[0, 1], 0.0, 1.0))
    reasons = explain_like(profile_ratings, movie_idx, movies, row_dict, prob)
    return prob, reasons


def verdict_from_prob(prob: float) -> str:
    """Map predicted like probability to Likely / Maybe / Unlikely using config thresholds."""
    if prob >= config.LIKE_PROB_LIKELY:
        return "Likely"
    if prob >= config.LIKE_PROB_MAYBE:
        return "Maybe"
    return "Unlikely"
