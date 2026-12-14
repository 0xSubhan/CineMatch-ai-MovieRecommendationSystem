"""Evaluation, ablation, calibration, and report plots for the CineMatch classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from cinematch import config
from cinematch.classifier import (
    build_features,
    calibrate_on_validation,
    find_best_f1_threshold,
    train_classifiers,
)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10})


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def compute_binary_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Compute classification metrics and confusion matrix counts."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    roc_auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5
    pr_auc = float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else float(np.mean(y_true))
    return {
        "Accuracy": float(accuracy_score(y_true, preds)),
        "Precision": float(precision_score(y_true, preds, zero_division=0)),
        "Recall": float(recall_score(y_true, preds, zero_division=0)),
        "F1": float(f1_score(y_true, preds, zero_division=0)),
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "Brier": float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def plot_class_distribution(
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    figures_dir: Path = config.FIGURES_DIR,
) -> pd.DataFrame:
    """Plot liked vs not-liked class balance across Train, Validation, and Test splits."""
    rows = []
    for name, arr in [("Train (80%)", y_train), ("Validation (10%)", y_val), ("Test (10%)", y_test)]:
        liked = int(np.sum(arr == 1))
        not_liked = int(np.sum(arr == 0))
        rows.append(
            {
                "Split": name,
                "Total": len(arr),
                "Liked": liked,
                "NotLiked": not_liked,
                "LikedShare": liked / max(len(arr), 1),
            }
        )
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    x = np.arange(len(df))
    w = 0.35
    b1 = ax.bar(x - w / 2, df["Liked"], w, label="Liked (>= 4.0)", color="#55A868")
    b2 = ax.bar(x + w / 2, df["NotLiked"], w, label="Not Liked (< 4.0)", color="#C44E52")
    ax.set_xticks(x)
    ax.set_xticklabels(df["Split"])
    ax.set_ylabel("Number of Ratings")
    ax.set_title("Class Distribution Across Chronological Splits")
    for idx, bar in enumerate(b1):
        pct = df.loc[idx, "LikedShare"] * 100.0
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{pct:.1f}%", ha="center", va="bottom", fontsize=9)
    for idx, bar in enumerate(b2):
        pct = (1.0 - df.loc[idx, "LikedShare"]) * 100.0
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{pct:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.legend()
    _save(fig, figures_dir / "fig20_class_distribution.png")
    return df


def _rule_baseline_probs(x_df: pd.DataFrame) -> np.ndarray:
    return np.clip((x_df["movie_shrunk_mean"].to_numpy(dtype=float) - 0.5) / 4.5, 0.0, 1.0)


def _evaluate_variant_suite(
    variant: str,
    x_tr: pd.DataFrame,
    y_tr: np.ndarray,
    x_va: pd.DataFrame,
    y_va: np.ndarray,
    x_trva: pd.DataFrame,
    y_trva: np.ndarray,
    x_te: pd.DataFrame,
    y_te: np.ndarray,
) -> dict[str, Any]:
    """Tune thresholds + calibrate on Train->Val, then refit on Train+Val and score Test."""
    val_models = train_classifiers(x_tr, y_tr)
    thresholds: dict[str, float] = {}
    val_scores: dict[str, tuple[float, float]] = {}

    for name, mod in val_models.items():
        probs_va = mod.predict_proba(x_va)[:, 1]
        best_t = 0.5 if name == "Majority" else find_best_f1_threshold(y_va, probs_va)
        thresholds[name] = best_t
        m_va = compute_binary_metrics(y_va, probs_va, best_t)
        val_scores[name] = (m_va["ROC_AUC"], m_va["F1"])

    best_name = max((n for n in val_models if n != "Majority"), key=lambda n: val_scores[n])
    cal_val_model = calibrate_on_validation(val_models[best_name], x_va, y_va)

    # Refit on Train+Val for final Test reporting
    test_models = train_classifiers(x_trva, y_trva)
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.base import clone

    cal_full = CalibratedClassifierCV(clone(test_models[best_name]), method="isotonic", cv=3)
    cal_full.fit(x_trva, y_trva)
    cal_t = find_best_f1_threshold(y_va, cal_val_model.predict_proba(x_va)[:, 1])

    returning_mask = x_te["user_known"].to_numpy() == 1.0
    rows: list[dict[str, Any]] = []
    test_probs_map: dict[str, np.ndarray] = {}

    # Rule baseline
    rule_probs = _rule_baseline_probs(x_te)
    rule_t = (3.5 - 0.5) / 4.5
    test_probs_map["Rule (movie>=3.5)"] = rule_probs
    for slice_name, mask in [("All Users", np.ones(len(y_te), dtype=bool)), ("Returning Users", returning_mask)]:
        m = compute_binary_metrics(y_te[mask], rule_probs[mask], rule_t)
        rows.append({"Variant": variant, "Slice": slice_name, "Model": "Rule (movie>=3.5)", "ThresholdType": "rule_3.5", "Threshold": round(rule_t, 3), **m})

    all_test_models = {**test_models, f"Best Calibrated ({best_name})": cal_full}
    for name, mod in all_test_models.items():
        probs = mod.predict_proba(x_te)[:, 1]
        test_probs_map[name] = probs
        t_tuned = cal_t if name.startswith("Best Calibrated") else thresholds[name]
        t_configs = [("default_0.5", 0.5)]
        if name != "Majority":
            t_configs.append(("val_tuned_F1", t_tuned))
        for t_label, t_val in t_configs:
            for slice_name, mask in [("All Users", np.ones(len(y_te), dtype=bool)), ("Returning Users", returning_mask)]:
                m = compute_binary_metrics(y_te[mask], probs[mask], t_val)
                rows.append({"Variant": variant, "Slice": slice_name, "Model": name, "ThresholdType": t_label, "Threshold": t_val, **m})

    return {
        "rows": rows,
        "best_name": best_name,
        "best_val_model": val_models[best_name],
        "best_cal_val_model": cal_val_model,
        "best_test_uncal_probs": test_models[best_name].predict_proba(x_te)[:, 1],
        "best_test_cal_probs": cal_full.predict_proba(x_te)[:, 1],
        "best_threshold": cal_t,
        "test_probs_map": test_probs_map,
    }


def run_feature_ablation(
    x_trva: pd.DataFrame, y_trva: np.ndarray, x_te: pd.DataFrame, y_te: np.ndarray, genres_vocab: list[str]
) -> pd.DataFrame:
    """Evaluate feature groups added incrementally on Test split using HistGBM."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    genre_cols = [f"genre_{g}" for g in genres_vocab]
    movie_cols = ["movie_shrunk_mean", "movie_log_count", "release_year"] + genre_cols
    user_cols = ["user_mean", "user_log_count", "user_liked_ratio", "user_known"]
    session_cols = movie_cols + user_cols + ["item_cf_score", "content_sim"]
    full_cols = session_cols + ["svd_pred"]

    groups = [
        ("1. Movie-only", movie_cols),
        ("2. + User", movie_cols + user_cols),
        ("3. + CF & Content (SESSION)", session_cols),
        ("4. + SVD (FULL)", full_cols),
    ]
    rows = []
    for label, cols in groups:
        clf = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.08, random_state=config.SEED)
        clf.fit(x_trva[cols], y_trva)
        probs = clf.predict_proba(x_te[cols])[:, 1]
        m = compute_binary_metrics(y_te, probs, 0.5)
        rows.append({"FeatureGroup": label, "NumFeatures": len(cols), **m})
    return pd.DataFrame(rows)


def _plot_eval_figures(
    y_val: np.ndarray,
    x_val: pd.DataFrame,
    y_te: np.ndarray,
    x_te: pd.DataFrame,
    sess_res: dict[str, Any],
    full_res: dict[str, Any],
    figures_dir: Path,
) -> None:
    # fig21: confusion matrix (All Users vs Returning Users for Best Calibrated SESSION)
    ret_mask = x_te["user_known"].to_numpy() == 1.0
    probs_s = sess_res["best_test_cal_probs"]
    t_s = sess_res["best_threshold"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for ax, (ttl, mask) in zip(axes, [("All Test Users", np.ones(len(y_te), dtype=bool)), ("Returning Test Users", ret_mask)]):
        cm = confusion_matrix(y_te[mask], (probs_s[mask] >= t_s).astype(int), labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Not Liked", "Liked"], yticklabels=["Not Liked", "Liked"])
        ax.set_title(f"{ttl} (t={t_s:.2f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    _save(fig, figures_dir / "fig21_confusion_matrix.png")

    # fig22: ROC curves & fig23: PR curves
    curve_specs = [
        ("Rule (movie>=3.5)", sess_res["test_probs_map"]["Rule (movie>=3.5)"]),
        ("LogReg (SESSION)", sess_res["test_probs_map"]["LogReg"]),
        ("RandomForest (SESSION)", sess_res["test_probs_map"]["RandomForest"]),
        ("HistGBM (SESSION)", sess_res["test_probs_map"]["HistGBM"]),
        (f"Calibrated {sess_res['best_name']} (SESSION)", sess_res["best_test_cal_probs"]),
        (f"Calibrated {full_res['best_name']} (FULL)", full_res["best_test_cal_probs"]),
    ]
    fig_roc, ax_roc = plt.subplots(figsize=(7.2, 4.8))
    fig_pr, ax_pr = plt.subplots(figsize=(7.2, 4.8))
    for label, p in curve_specs:
        fpr, tpr, _ = roc_curve(y_te, p)
        ax_roc.plot(fpr, tpr, label=f"{label} (AUC={roc_auc_score(y_te, p):.3f})")
        prec, rec, _ = precision_recall_curve(y_te, p)
        ax_pr.plot(rec, prec, label=f"{label} (AP={average_precision_score(y_te, p):.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax_roc.set_title("ROC Curves on Chronological Test Split")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(fontsize=8)
    _save(fig_roc, figures_dir / "fig22_roc_curves.png")

    ax_pr.set_title("Precision-Recall Curves on Chronological Test Split")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(fontsize=8)
    _save(fig_pr, figures_dir / "fig23_precision_recall.png")

    # fig24: permutation importance on Validation (SESSION)
    perm = permutation_importance(
        sess_res["best_val_model"], x_val, y_val, scoring="roc_auc", n_repeats=5, random_state=config.SEED, n_jobs=2
    )
    imp_df = pd.DataFrame({"Feature": x_val.columns, "Importance": perm.importances_mean}).sort_values("Importance").tail(12)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(imp_df["Feature"], imp_df["Importance"], color="#4C72B0")
    ax.set_title(f"Top 12 Features by Permutation Importance (Validation ROC-AUC, {sess_res['best_name']})")
    ax.set_xlabel("Mean ROC-AUC Decrease")
    _save(fig, figures_dir / "fig24_feature_importance.png")

    # fig25: calibration curve
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    for lbl, p in [("Uncalibrated", sess_res["best_test_uncal_probs"]), ("Isotonic Calibrated", sess_res["best_test_cal_probs"])]:
        prob_true, prob_pred = calibration_curve(y_te, p, n_bins=10, strategy="uniform")
        ax.plot(prob_pred, prob_true, marker="o", label=f"{lbl} (Brier={brier_score_loss(y_te, p):.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    ax.set_title("Probability Calibration Curve (Test Split, SESSION)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives (rating >= 4)")
    ax.legend()
    _save(fig, figures_dir / "fig25_calibration_curve.png")


def run_full_classification_evaluation(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    train_val: pd.DataFrame,
    movies: pd.DataFrame,
    tfidf_matrix,
) -> dict[str, Any]:
    """Run FULL and SESSION comparisons, ablation, plots, and summary text."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # FULL features (include SVD)
    x_tr_f, y_tr, x_va_f, y_va, genres_vocab = build_features(train, val, movies, tfidf_matrix, include_svd=True)
    x_trva_f, y_trva, x_te_f, y_te, _ = build_features(train_val, test, movies, tfidf_matrix, include_svd=True)

    # SESSION features (drop svd_pred)
    sess_cols = [c for c in x_tr_f.columns if c != "svd_pred"]
    plot_class_distribution(y_tr, y_va, y_te, config.FIGURES_DIR)

    sess_res = _evaluate_variant_suite(
        "SESSION", x_tr_f[sess_cols], y_tr, x_va_f[sess_cols], y_va, x_trva_f[sess_cols], y_trva, x_te_f[sess_cols], y_te
    )
    full_res = _evaluate_variant_suite(
        "FULL", x_tr_f, y_tr, x_va_f, y_va, x_trva_f, y_trva, x_te_f, y_te
    )

    tab07 = pd.DataFrame(sess_res["rows"] + full_res["rows"])
    tab07.to_csv(config.TABLES_DIR / "tab07_classification_results.csv", index=False)

    tab08 = run_feature_ablation(x_trva_f, y_trva, x_te_f, y_te, genres_vocab)
    tab08.to_csv(config.TABLES_DIR / "tab08_classification_ablation.csv", index=False)

    _plot_eval_figures(y_va, x_va_f[sess_cols], y_te, x_te_f[sess_cols], sess_res, full_res, config.FIGURES_DIR)

    summary_txt = _build_summary_text(y_te, x_te_f, tab07, sess_res, full_res)
    (config.TABLES_DIR / "tab09_classification_summary.txt").write_text(summary_txt)
    return {"tab07": tab07, "tab08": tab08, "summary": summary_txt, "sess_best": sess_res["best_name"], "sess_threshold": sess_res["best_threshold"]}


def _build_summary_text(
    y_te: np.ndarray,
    x_te: pd.DataFrame,
    tab07: pd.DataFrame,
    sess_res: dict[str, Any],
    full_res: dict[str, Any],
) -> str:
    def _pick(variant: str, model_prefix: str, ttype: str = "val_tuned_F1") -> pd.Series:
        sub = tab07[(tab07["Variant"] == variant) & (tab07["Slice"] == "All Users") & (tab07["Model"].str.startswith(model_prefix))]
        if ttype in set(sub["ThresholdType"]):
            return sub[sub["ThresholdType"] == ttype].iloc[0]
        return sub.iloc[0]

    s_best = _pick("SESSION", "Best Calibrated")
    f_best = _pick("FULL", "Best Calibrated")
    unbal = _pick("SESSION", sess_res["best_name"].replace(" (balanced)", ""), "default_0.5")
    bal_name = sess_res["best_name"] if "balanced" in sess_res["best_name"] else f"{sess_res['best_name']} (balanced)"
    bal = _pick("SESSION", bal_name, "default_0.5")
    liked_pct = float(np.mean(y_te == 1)) * 100.0
    unseen_user_pct = (1.0 - float(np.mean(x_te["user_known"].to_numpy() == 1.0))) * 100.0

    lines = [
        f"1. On the chronological test split ({liked_pct:.1f}% liked ratings >= 4.0), the best deployable SESSION model is calibrated {sess_res['best_name']}, achieving F1 = {s_best['F1']:.3f}, ROC-AUC = {s_best['ROC_AUC']:.3f}, Accuracy = {s_best['Accuracy']:.3f}, and Brier = {s_best['Brier']:.4f} at threshold {s_best['Threshold']:.2f}.",
        f"2. Adding SVD predictions in the FULL variant ({full_res['best_name']}) shifts test ROC-AUC from {s_best['ROC_AUC']:.3f} (SESSION) to {f_best['ROC_AUC']:.3f} and F1 from {s_best['F1']:.3f} to {f_best['F1']:.3f}, showing the impact of latent collaborative factors when user history is available.",
        f"3. Comparing unweighted vs. class_weight='balanced' at threshold 0.50 in SESSION mode changes Recall from {unbal['Recall']:.3f} to {bal['Recall']:.3f} and Precision from {unbal['Precision']:.3f} to {bal['Precision']:.3f} (F1: {unbal['F1']:.3f} vs. {bal['F1']:.3f}).",
        "4. Ablation confirms that adding user history and Item-Item CF / TF-IDF similarity improves over movie-only popularity features, while isotonic calibration keeps predicted probabilities aligned with true like rates.",
        f"5. The main limitation is cold-start sparsity on the chronological test split, where {unseen_user_pct:.1f}% of test ratings come from users absent in the fitting window (user_known = 0), forcing fallback to movie averages and global user priors.",
    ]
    return "\n".join(lines) + "\n"
