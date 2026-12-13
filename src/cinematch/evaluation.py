"""Chronological evaluation, metrics, alpha tuning, and ablation studies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from cinematch import config
from cinematch.models.collaborative import ItemItemCF, SVDModel
from cinematch.models.content import ContentModel
from cinematch.models.hybrid import HybridModel
from cinematch.models.popularity import PopularityModel


def chronological_split(
    ratings: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split sorted ratings into 80% train, 10% val, 10% test, plus train+val."""
    ordered = ratings.sort_values("timestamp").reset_index(drop=True)
    n = len(ordered)
    i_tr = int(0.80 * n)
    i_va = int(0.90 * n)
    train = ordered.iloc[:i_tr].copy()
    val = ordered.iloc[i_tr:i_va].copy()
    test = ordered.iloc[i_va:].copy()
    train_val = ordered.iloc[:i_va].copy()
    return train, val, test, train_val


def precision_recall_ndcg_at_k(
    ranked_idxs: np.ndarray, relevant: set[int], k: int
) -> tuple[float, float, float]:
    """Compute binary Precision@K, Recall@K, and NDCG@K for one user."""
    if k <= 0 or not relevant:
        return 0.0, 0.0, 0.0
    top = ranked_idxs[:k]
    hits = np.array([1.0 if int(i) in relevant else 0.0 for i in top], dtype=np.float64)
    prec = float(hits.sum() / k)
    rec = float(hits.sum() / len(relevant))
    discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
    dcg = float(np.sum(hits * discounts))
    ideal_len = min(len(relevant), k)
    idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_len + 2))))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return prec, rec, ndcg


def rmse_mae(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Compute Root Mean Squared Error and Mean Absolute Error."""
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(diff**2))), float(np.mean(np.abs(diff)))


def _fit_all_models(
    fit_df: pd.DataFrame,
    n_items: int,
    tfidf_matrix: sparse.csr_matrix,
    svd_factors: int,
) -> tuple[PopularityModel, ContentModel, ItemItemCF, SVDModel]:
    pop = PopularityModel().fit(fit_df, n_items)
    content = ContentModel(tfidf_matrix)
    item_cf = ItemItemCF(k=config.ITEM_KNN_K).fit(fit_df, n_items)
    svd = SVDModel(n_factors=svd_factors, seed=config.SEED).fit(fit_df, n_items)
    return pop, content, item_cf, svd


def _evaluate_rating_predictions(
    fit_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    pop: PopularityModel,
    content: ContentModel,
    item_cf: ItemItemCF,
    svd: SVDModel,
    alpha: float,
) -> tuple[dict[str, tuple[float, float]], float]:
    user_hist: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for uid, grp in fit_df.groupby("userId"):
        user_hist[int(uid)] = (grp["idx"].to_numpy(dtype=np.int32), grp["rating"].to_numpy(dtype=np.float32))

    y_true = eval_df["rating"].to_numpy(dtype=np.float64)
    preds: dict[str, list[float]] = {k: [] for k in ("Popularity", "Content", "Item-Item CF", "SVD", "Hybrid")}
    n_fallback = 0
    hybrid = HybridModel(alpha=alpha)

    for row in eval_df.itertuples(index=False):
        u, i = int(row.userId), int(row.idx)
        if svd.is_fallback_pair(u, i):
            n_fallback += 1
        p_pop = pop.predict(u, i)
        p_cf = item_cf.predict(u, i)
        p_svd = svd.predict(u, i)
        if u in user_hist:
            idxs, vals = user_hist[u]
            fb = float(svd.item_means[i]) if svd.seen_items[i] else svd.user_means.get(u, svd.global_mean)
            p_con = content.predict_from_history(i, idxs, vals, fb, k=config.ITEM_KNN_K)
        else:
            p_con = float(svd.item_means[i]) if svd.seen_items[i] else svd.global_mean

        preds["Popularity"].append(p_pop)
        preds["Content"].append(p_con)
        preds["Item-Item CF"].append(p_cf)
        preds["SVD"].append(p_svd)
        preds["Hybrid"].append(hybrid.predict_rating(p_con, p_svd))

    metrics = {name: rmse_mae(y_true, np.array(vals)) for name, vals in preds.items()}
    return metrics, n_fallback / max(len(eval_df), 1)


def _rank_candidates(scores: np.ndarray, exclude_idxs: np.ndarray) -> np.ndarray:
    masked = scores.copy()
    if len(exclude_idxs):
        masked[exclude_idxs] = -np.inf
    return np.argsort(-masked)


def _evaluate_ranking(
    fit_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    n_items: int,
    pop: PopularityModel,
    content: ContentModel,
    item_cf: ItemItemCF,
    svd: SVDModel,
    alpha: float,
    ks: tuple[int, ...] = (5, 10, 20),
) -> pd.DataFrame:
    fit_by_user = {
        int(u): (g["idx"].to_numpy(dtype=np.int32), g["rating"].to_numpy(dtype=np.float32))
        for u, g in fit_df.groupby("userId")
    }
    rel_by_user = {
        int(u): set(g.loc[g["rating"] >= 4.0, "idx"].astype(int).tolist())
        for u, g in eval_df.groupby("userId")
    }
    eligible_users = sorted(u for u, rel in rel_by_user.items() if u in fit_by_user and len(rel) > 0)
    fit_pop_counts = np.bincount(fit_df["idx"].to_numpy(dtype=int), minlength=n_items).astype(np.float64)

    hybrid = HybridModel(alpha=alpha)
    model_names = ["Popularity", "Content", "Item-Item CF", "SVD", "Hybrid"]
    accum: dict[str, dict[str, list[float]]] = {
        m: {f"{met}@{k}": [] for k in ks for met in ("P", "R", "NDCG")} for m in model_names
    }
    recs_10: dict[str, set[int]] = {m: set() for m in model_names}
    pop_10: dict[str, list[float]] = {m: [] for m in model_names}

    for u in eligible_users:
        seen_idxs, seen_vals = fit_by_user[u]
        rel = rel_by_user[u]
        prof = content.build_user_profile(seen_idxs, seen_vals)
        c_scores = content.score_profile(prof)
        svd_scores = svd.predict_user(u)
        scores_map = {
            "Popularity": pop.predict_user(u),
            "Content": c_scores,
            "Item-Item CF": item_cf.predict_user(u),
            "SVD": svd_scores,
            "Hybrid": hybrid.score(c_scores, svd_scores),
        }
        for m, sc in scores_map.items():
            ranked = _rank_candidates(sc, seen_idxs)
            for k in ks:
                p, r, ndcg = precision_recall_ndcg_at_k(ranked, rel, k)
                accum[m][f"P@{k}"].append(p)
                accum[m][f"R@{k}"].append(r)
                accum[m][f"NDCG@{k}"].append(ndcg)
            top10 = ranked[:10]
            recs_10[m].update(int(x) for x in top10)
            pop_10[m].append(float(np.mean(fit_pop_counts[top10])))

    rows = []
    for m in model_names:
        row: dict[str, Any] = {"Model": m, "EligibleUsers": len(eligible_users)}
        for k in ks:
            for met in ("P", "R", "NDCG"):
                row[f"{met}@{k}"] = float(np.mean(accum[m][f"{met}@{k}"])) if eligible_users else 0.0
        row["Coverage@10"] = len(recs_10[m]) / n_items
        row["AvgPopularity@10"] = float(np.mean(pop_10[m])) if pop_10[m] else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_split(
    fit_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    n_items: int,
    tfidf_matrix: sparse.csr_matrix,
    alpha: float = config.DEFAULT_ALPHA,
    svd_factors: int = config.SVD_FACTORS,
) -> pd.DataFrame:
    """Fit models on ``fit_df`` and return full comparison metrics on ``eval_df``."""
    pop, content, item_cf, svd = _fit_all_models(fit_df, n_items, tfidf_matrix, svd_factors)
    rating_metrics, fallback_rate = _evaluate_rating_predictions(
        fit_df, eval_df, pop, content, item_cf, svd, alpha=alpha
    )
    ranking_df = _evaluate_ranking(fit_df, eval_df, n_items, pop, content, item_cf, svd, alpha=alpha)
    ranking_df["RMSE"] = ranking_df["Model"].map(lambda m: rating_metrics[m][0])
    ranking_df["MAE"] = ranking_df["Model"].map(lambda m: rating_metrics[m][1])
    ranking_df["FallbackRate"] = fallback_rate
    cols = [
        "Model", "RMSE", "MAE",
        "P@5", "R@5", "NDCG@5",
        "P@10", "R@10", "NDCG@10",
        "P@20", "R@20", "NDCG@20",
        "Coverage@10", "AvgPopularity@10", "FallbackRate",
    ]
    return ranking_df[cols]


def tune_alpha(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    n_items: int,
    tfidf_matrix: sparse.csr_matrix,
    alphas: list[float] | None = None,
) -> tuple[float, pd.DataFrame]:
    """Grid-search hybrid alpha on validation split by NDCG@10."""
    grid = alphas if alphas is not None else [round(i * 0.1, 1) for i in range(11)]
    pop, content, item_cf, svd = _fit_all_models(train_df, n_items, tfidf_matrix, config.SVD_FACTORS)
    rows = []
    for a in grid:
        r_metrics, _ = _evaluate_rating_predictions(train_df, val_df, pop, content, item_cf, svd, alpha=a)
        rank_df = _evaluate_ranking(train_df, val_df, n_items, pop, content, item_cf, svd, alpha=a, ks=(10,))
        h_row = rank_df[rank_df["Model"] == "Hybrid"].iloc[0]
        rows.append(
            {
                "alpha": a,
                "RMSE": r_metrics["Hybrid"][0],
                "MAE": r_metrics["Hybrid"][1],
                "P@10": float(h_row["P@10"]),
                "R@10": float(h_row["R@10"]),
                "NDCG@10": float(h_row["NDCG@10"]),
            }
        )
    curve_df = pd.DataFrame(rows)
    best_row = curve_df.sort_values(["NDCG@10", "RMSE"], ascending=[False, True]).iloc[0]
    return float(best_row["alpha"]), curve_df


def run_ablation_studies(
    fit_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    n_items: int,
    combined_tfidf: sparse.csr_matrix,
    fields_dir: Path,
    best_alpha: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run TF-IDF field ablation, hybrid alpha endpoints, and SVD factor sensitivity."""
    pop, _, item_cf, svd50 = _fit_all_models(fit_df, n_items, combined_tfidf, config.SVD_FACTORS)
    field_rows = []
    for name in ["genres", "keywords", "cast", "director", "overview", "all_fields"]:
        mat = combined_tfidf if name == "all_fields" else sparse.load_npz(fields_dir / f"{name}.npz").tocsr()
        c_mod = ContentModel(mat)
        rdf = _evaluate_ranking(fit_df, eval_df, n_items, pop, c_mod, item_cf, svd50, alpha=best_alpha, ks=(10,))
        c_row = rdf[rdf["Model"] == "Content"].iloc[0]
        field_rows.append(
            {
                "Study": "TF-IDF Field",
                "Setting": name,
                "P@10": float(c_row["P@10"]),
                "R@10": float(c_row["R@10"]),
                "NDCG@10": float(c_row["NDCG@10"]),
            }
        )

    alpha_rows = []
    c_full = ContentModel(combined_tfidf)
    for a, label in [(0.0, "alpha=0.0 (CF only)"), (best_alpha, f"alpha={best_alpha} (Best Hybrid)"), (1.0, "alpha=1.0 (Content only)")]:
        rm, _ = _evaluate_rating_predictions(fit_df, eval_df, pop, c_full, item_cf, svd50, alpha=a)
        rdf = _evaluate_ranking(fit_df, eval_df, n_items, pop, c_full, item_cf, svd50, alpha=a, ks=(10,))
        h_row = rdf[rdf["Model"] == "Hybrid"].iloc[0]
        alpha_rows.append(
            {
                "Study": "Hybrid Alpha",
                "Setting": label,
                "RMSE": rm["Hybrid"][0],
                "P@10": float(h_row["P@10"]),
                "R@10": float(h_row["R@10"]),
                "NDCG@10": float(h_row["NDCG@10"]),
            }
        )

    svd_rows = []
    for k_fac in [10, 20, 50, 100]:
        svd_k = SVDModel(n_factors=k_fac, seed=config.SEED).fit(fit_df, n_items)
        rm, _ = _evaluate_rating_predictions(fit_df, eval_df, pop, c_full, item_cf, svd_k, alpha=best_alpha)
        rdf = _evaluate_ranking(fit_df, eval_df, n_items, pop, c_full, item_cf, svd_k, alpha=best_alpha, ks=(10,))
        s_row = rdf[rdf["Model"] == "SVD"].iloc[0]
        svd_rows.append(
            {
                "Study": "SVD Factors",
                "Setting": f"factors={k_fac}",
                "factors": k_fac,
                "RMSE": rm["SVD"][0],
                "MAE": rm["SVD"][1],
                "P@10": float(s_row["P@10"]),
                "NDCG@10": float(s_row["NDCG@10"]),
            }
        )

    return pd.DataFrame(field_rows), pd.DataFrame(alpha_rows), pd.DataFrame(svd_rows)
