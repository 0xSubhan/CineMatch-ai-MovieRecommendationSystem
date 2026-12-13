"""Phase 2-4 offline training: TF-IDF, Item-Item CF, SVD, SBERT embeddings, and meta.json."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import pandas as pd
from scipy import sparse

from cinematch import config
from cinematch.features import build_tfidf_features, save_tfidf_features
from cinematch.models.collaborative import ItemItemCF, SVDModel
from cinematch.models.popularity import PopularityModel
from cinematch.models.semantic_search import SemanticSearch


def train_and_save_all(skip_sbert_if_exists: bool = True) -> None:
    """Train all offline CineMatch artifacts on the full dataset and save to models/."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    movies = pd.read_pickle(config.PROCESSED_DATA_DIR / "movies.pkl")
    ratings = pd.read_pickle(config.PROCESSED_DATA_DIR / "ratings.pkl")
    n_items = len(movies)

    combined_tfidf, field_matrices = build_tfidf_features(movies)
    save_tfidf_features(combined_tfidf, field_matrices, config.MODELS_DIR)

    pop_model = PopularityModel().fit(ratings, n_items)
    joblib.dump(pop_model, config.MODELS_DIR / "popularity.pkl")

    cf_model = ItemItemCF(k=config.ITEM_KNN_K).fit(ratings, n_items)
    sparse.save_npz(config.MODELS_DIR / "item_user.npz", cf_model.norm_item_user)
    joblib.dump(cf_model, config.MODELS_DIR / "item_cf.pkl")

    svd_model = SVDModel(n_factors=config.SVD_FACTORS, seed=config.SEED).fit(ratings, n_items)
    joblib.dump(svd_model, config.MODELS_DIR / "svd.pkl")

    sbert_path = config.MODELS_DIR / "sbert_embeddings.npy"
    if skip_sbert_if_exists and sbert_path.is_file():
        sbert = SemanticSearch.load(sbert_path, config.SBERT_MODEL)
    else:
        sbert = SemanticSearch.build_and_save(movies, sbert_path, config.SBERT_MODEL)

    meta_path = config.MODELS_DIR / "meta.json"
    existing_meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta = {
        "alpha": existing_meta.get("alpha", config.DEFAULT_ALPHA),
        "default_lambda": config.DEFAULT_LAMBDA,
        "sbert_model": config.SBERT_MODEL,
        "svd_factors": config.SVD_FACTORS,
        "svd_backend": svd_model.backend,
        "item_knn_k": config.ITEM_KNN_K,
        "catalog_size": int(n_items),
        "n_ratings": int(len(ratings)),
        "build_date": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"TRAIN OK: movies={n_items} tfidf={combined_tfidf.shape} "
        f"svd_backend={svd_model.backend} sbert={sbert.embeddings.shape}"
    )


if __name__ == "__main__":
    train_and_save_all(skip_sbert_if_exists=False)
