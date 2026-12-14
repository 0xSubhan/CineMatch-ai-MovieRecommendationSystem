"""Script 05: Train and save the calibrated SESSION Like Classifier (models/like_classifier.pkl)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV

from cinematch import config
from cinematch.classifier import (
    LikeClassifierBundle,
    build_features,
    find_best_f1_threshold,
    train_classifiers,
)
from cinematch.classifier_eval import compute_binary_metrics
from cinematch.evaluation import chronological_split
from cinematch.features import load_tfidf_matrix


def main() -> None:
    movies = pd.read_pickle(config.PROCESSED_DATA_DIR / "movies.pkl")
    ratings = pd.read_pickle(config.PROCESSED_DATA_DIR / "ratings.pkl")
    tfidf = load_tfidf_matrix()

    train, val, _, _ = chronological_split(ratings)
    x_tr, y_tr, x_va, y_va, genres_vocab = build_features(
        train, val, movies, tfidf, include_svd=False
    )

    val_models = train_classifiers(x_tr, y_tr)
    best_name = max(
        (n for n in val_models if n != "Majority"),
        key=lambda n: (
            compute_binary_metrics(y_va, val_models[n].predict_proba(x_va)[:, 1], 0.5)["ROC_AUC"],
            compute_binary_metrics(y_va, val_models[n].predict_proba(x_va)[:, 1], 0.5)["F1"],
        ),
    )

    # Fit calibrated model on full ratings (SESSION variant) for online inference
    x_all, y_all, _, _, _ = build_features(ratings, None, movies, tfidf, include_svd=False)
    base_est = clone(val_models[best_name])
    cal_model = CalibratedClassifierCV(base_est, method="isotonic", cv=3)
    cal_model.fit(x_all, y_all)

    # Threshold tuned on validation probabilities of the calibrated train->val model
    from sklearn.frozen import FrozenEstimator

    val_cal = CalibratedClassifierCV(FrozenEstimator(val_models[best_name]), method="isotonic")
    val_cal.fit(x_va, y_va)
    best_t = find_best_f1_threshold(y_va, val_cal.predict_proba(x_va)[:, 1])

    n_items = len(movies)
    m_sum = np.bincount(ratings["idx"].to_numpy(dtype=int), weights=ratings["rating"].to_numpy(dtype=float), minlength=n_items).astype(np.float32)
    m_cnt = np.bincount(ratings["idx"].to_numpy(dtype=int), minlength=n_items).astype(np.float32)
    build_date = datetime.now(timezone.utc).isoformat()

    bundle = LikeClassifierBundle(
        model=cal_model,
        threshold=best_t,
        variant="SESSION",
        feature_names=list(x_all.columns),
        genres_vocab=genres_vocab,
        movie_sum=m_sum,
        movie_cnt=m_cnt,
        global_mean=float(ratings["rating"].mean()),
        global_liked_ratio=float((ratings["rating"] >= config.LIKED_RATING_THRESHOLD).mean()),
        median_year=float(movies["year"].astype("float64").median()),
        model_name=best_name,
        build_date=build_date,
    )
    joblib.dump(bundle, config.MODELS_DIR / "like_classifier.pkl", compress=3)

    meta_path = config.MODELS_DIR / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta["classifier"] = {
        "model_name": best_name,
        "variant": "SESSION",
        "threshold": best_t,
        "build_date": build_date,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"CLASSIFIER TRAIN OK: model={best_name} variant=SESSION threshold={best_t} features={len(bundle.feature_names)}")


if __name__ == "__main__":
    main()
