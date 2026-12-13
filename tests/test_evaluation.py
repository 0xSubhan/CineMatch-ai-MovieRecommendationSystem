"""Tests for chronological split and evaluation metrics (Phase 6)."""

import numpy as np
import pandas as pd

from cinematch.evaluation import chronological_split, precision_recall_ndcg_at_k
from cinematch.models.popularity import PopularityModel


def test_chronological_split_no_leakage() -> None:
    ratings = pd.DataFrame(
        {
            "userId": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "idx": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "rating": [4.0] * 10,
            "timestamp": [10, 2, 8, 1, 9, 4, 7, 3, 6, 5],
        }
    )
    train, val, test, train_val = chronological_split(ratings)
    assert len(train) == 8 and len(val) == 1 and len(test) == 1
    assert len(train_val) == 9
    assert train["timestamp"].max() <= val["timestamp"].min()
    assert val["timestamp"].max() <= test["timestamp"].min()


def test_precision_recall_ndcg_toy() -> None:
    ranked = np.array([10, 20, 30, 40, 50])
    relevant = {20, 40, 99}
    p, r, ndcg = precision_recall_ndcg_at_k(ranked, relevant, k=4)
    assert np.isclose(p, 2.0 / 4.0)
    assert np.isclose(r, 2.0 / 3.0)
    expected_dcg = 1.0 / np.log2(3) + 1.0 / np.log2(5)
    expected_idcg = 1.0 / np.log2(2) + 1.0 / np.log2(3) + 1.0 / np.log2(4)
    assert np.isclose(ndcg, expected_dcg / expected_idcg)


def test_popularity_uses_only_fit_ratings() -> None:
    fit_df = pd.DataFrame(
        {"userId": [1, 2, 1], "idx": [0, 0, 1], "rating": [5.0, 5.0, 2.0], "timestamp": [1, 2, 3]}
    )
    pop = PopularityModel().fit(fit_df, n_items=4)
    assert pop.scores[0] > pop.scores[2] > pop.scores[1]
    assert np.isclose(pop.scores[2], pop.scores[3])
