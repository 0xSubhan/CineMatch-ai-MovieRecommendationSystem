"""Script 06: Evaluate FULL & SESSION classifiers, run ablation, and save fig20-fig25 & tab07-tab09."""

from __future__ import annotations

import pandas as pd

from cinematch import config
from cinematch.classifier_eval import run_full_classification_evaluation
from cinematch.evaluation import chronological_split
from cinematch.features import load_tfidf_matrix


def main() -> None:
    movies = pd.read_pickle(config.PROCESSED_DATA_DIR / "movies.pkl")
    ratings = pd.read_pickle(config.PROCESSED_DATA_DIR / "ratings.pkl")
    tfidf = load_tfidf_matrix()

    train, val, test, train_val = chronological_split(ratings)
    res = run_full_classification_evaluation(train, val, test, train_val, movies, tfidf)

    tab07 = res["tab07"]
    print(tab07[tab07["Slice"] == "All Users"][["Variant", "Model", "ThresholdType", "Accuracy", "F1", "ROC_AUC", "PR_AUC", "Brier"]].to_string(index=False))
    print("\n--- ABLATION ---")
    print(res["tab08"][["FeatureGroup", "NumFeatures", "Accuracy", "F1", "ROC_AUC", "Brier"]].to_string(index=False))
    print("\n--- SUMMARY ---\n" + res["summary"])
    print(f"CLASSIFIER EVAL OK: best_session={res['sess_best']} threshold={res['sess_threshold']}")


if __name__ == "__main__":
    main()
