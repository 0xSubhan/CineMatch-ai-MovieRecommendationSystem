"""Tests for supervised binary like classifier and engine predict_like (Section 7)."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from cinematch import config
from cinematch.classifier import build_features, verdict_from_prob
from cinematch.engine import CineMatch
from cinematch.evaluation import chronological_split
from cinematch.features import load_tfidf_matrix


def test_features_leave_one_out_invariance() -> None:
    movies = pd.read_pickle(config.PROCESSED_DATA_DIR / "movies.pkl")
    tfidf = load_tfidf_matrix()

    base_ratings = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
            "idx": [0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3],
            "rating": [5.0, 4.0, 2.0, 4.5, 3.0, 4.0, 4.0, 2.5, 5.0, 1.5, 4.0, 4.5],
            "timestamp": list(range(1, 13)),
        }
    )
    flipped = base_ratings.copy()
    flipped.loc[0, "rating"] = 1.0  # Flip target row's own rating

    x_base, _, _, _, _ = build_features(base_ratings, None, movies, tfidf, include_svd=True, n_folds=3)
    x_flip, _, _, _, _ = build_features(flipped, None, movies, tfidf, include_svd=True, n_folds=3)
    assert np.allclose(x_base.iloc[0].to_numpy(), x_flip.iloc[0].to_numpy(), atol=1e-6)


def test_chronological_split_and_predict_like_contract() -> None:
    ratings = pd.read_pickle(config.PROCESSED_DATA_DIR / "ratings.pkl")
    tr, va, te, _ = chronological_split(ratings)
    assert tr["timestamp"].max() <= va["timestamp"].min()
    assert va["timestamp"].max() <= te["timestamp"].min()

    engine = CineMatch.load()
    picks = [idx for idx, _ in engine.popular_for_rating(8)]
    res = engine.predict_like({i: 4.5 for i in picks[:5]}, picks[6])
    assert set(res.keys()) == {"prob", "verdict", "reasons"}
    assert 0.0 <= res["prob"] <= 1.0
    assert res["verdict"] in ("Likely", "Maybe", "Unlikely")
    assert isinstance(res["reasons"], list) and len(res["reasons"]) >= 1

    prof = engine.profile({i: 4.5 for i in picks[:5]}, k=5)
    assert all("like_prob" in r.extra and 0.0 <= r.extra["like_prob"] <= 1.0 for r in prof.recs)


def test_verdict_thresholds() -> None:
    assert verdict_from_prob(config.LIKE_PROB_LIKELY) == "Likely"
    assert verdict_from_prob(0.85) == "Likely"
    assert verdict_from_prob(config.LIKE_PROB_LIKELY - 0.01) == "Maybe"
    assert verdict_from_prob(config.LIKE_PROB_MAYBE) == "Maybe"
    assert verdict_from_prob(config.LIKE_PROB_MAYBE - 0.01) == "Unlikely"
    assert verdict_from_prob(0.10) == "Unlikely"


def test_majority_baseline_accuracy_matches_majority_share() -> None:
    rng = np.random.default_rng(config.SEED)
    x_tr = pd.DataFrame({"a": rng.normal(size=100)})
    y_tr = np.array([1] * 60 + [0] * 40)
    x_te = pd.DataFrame({"a": rng.normal(size=50)})
    y_te = np.array([1] * 24 + [0] * 26)

    clf = DummyClassifier(strategy="most_frequent").fit(x_tr, y_tr)
    acc = float((clf.predict(x_te) == y_te).mean())
    assert np.isclose(acc, float(np.mean(y_te == 1)))
