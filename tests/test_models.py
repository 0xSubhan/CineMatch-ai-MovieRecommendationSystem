"""Tests for Phase 2 and Phase 3 models."""

import numpy as np
import pandas as pd

from cinematch import config
from cinematch.features import load_tfidf_matrix
from cinematch.models.collaborative import ItemItemCF, SVDModel
from cinematch.models.content import ContentModel
from cinematch.models.hybrid import HybridModel, min_max_norm
from cinematch.models.popularity import PopularityModel


def _toy_ratings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 2, 3, 3],
            "idx": [0, 1, 2, 0, 1, 3, 2, 3],
            "rating": [5.0, 4.0, 2.0, 4.5, 4.0, 3.0, 5.0, 2.5],
            "timestamp": [1, 2, 3, 4, 5, 6, 7, 8],
        }
    )


def test_popularity_and_collaborative_outputs() -> None:
    ratings = _toy_ratings()
    n_items = 6
    pop = PopularityModel().fit(ratings, n_items)
    cf = ItemItemCF(k=3).fit(ratings, n_items)
    svd_surprise = SVDModel(n_factors=4, force_fallback=False).fit(ratings, n_items)
    svd_scipy = SVDModel(n_factors=2, force_fallback=True).fit(ratings, n_items)

    for model in (pop, cf, svd_surprise, svd_scipy):
        scores = model.predict_user(1)
        assert scores.shape == (n_items,)
        assert np.all(np.isfinite(scores))
        assert 0.5 <= model.predict(1, 3) <= 5.0

    cf_temp = cf.score_from_ratings({0: 5.0, 1: 4.5})
    assert cf_temp.shape == (n_items,)
    assert np.all(np.isfinite(cf_temp))


def test_content_excludes_query_and_hybrid_extremes() -> None:
    tfidf = load_tfidf_matrix()
    content = ContentModel(tfidf)
    top = content.similar_to(0, k=10)
    assert len(top) == 10
    assert all(idx != 0 for idx, _ in top)

    c_scores = np.array([0.1, 0.9, 0.3, 0.5], dtype=np.float32)
    cf_scores = np.array([4.5, 2.0, 4.8, 3.0], dtype=np.float32)
    hybrid = HybridModel(alpha=0.5)

    h0 = hybrid.score(c_scores, cf_scores, alpha=0.0)
    h1 = hybrid.score(c_scores, cf_scores, alpha=1.0)
    assert np.array_equal(np.argsort(-h0), np.argsort(-min_max_norm(cf_scores)))
    assert np.array_equal(np.argsort(-h1), np.argsort(-min_max_norm(c_scores)))
