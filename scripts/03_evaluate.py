"""Phase 6 pipeline: chronological evaluation, alpha tuning, ablation, and report assets."""

from __future__ import annotations

import json

import pandas as pd

from cinematch import config
from cinematch.eval_plots import (
    plot_ablation_charts,
    plot_alpha_curve,
    plot_model_comparisons,
    plot_split_timeline,
)
from cinematch.evaluation import (
    chronological_split,
    evaluate_split,
    run_ablation_studies,
    tune_alpha,
)
from cinematch.features import load_tfidf_matrix


def main() -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    movies = pd.read_pickle(config.PROCESSED_DATA_DIR / "movies.pkl")
    ratings = pd.read_pickle(config.PROCESSED_DATA_DIR / "ratings.pkl")
    tfidf = load_tfidf_matrix()
    n_items = len(movies)

    train, val, test, train_val = chronological_split(ratings)
    plot_split_timeline(ratings, config.FIGURES_DIR)

    best_alpha, alpha_curve = tune_alpha(train, val, n_items, tfidf)
    plot_alpha_curve(alpha_curve, best_alpha, config.FIGURES_DIR)

    meta_path = config.MODELS_DIR / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta["alpha"] = best_alpha
    meta_path.write_text(json.dumps(meta, indent=2))

    comp_df = evaluate_split(train_val, test, n_items, tfidf, alpha=best_alpha)
    comp_df.to_csv(config.TABLES_DIR / "tab02_model_comparison.csv", index=False)
    plot_model_comparisons(comp_df, config.FIGURES_DIR)

    field_df, alpha_df, svd_df = run_ablation_studies(
        train_val, test, n_items, tfidf, config.TFIDF_FIELDS_DIR, best_alpha
    )
    ablation_df = pd.concat([field_df, alpha_df, svd_df], ignore_index=True)
    ablation_df.to_csv(config.TABLES_DIR / "tab03_ablation.csv", index=False)
    plot_ablation_charts(field_df, svd_df, config.FIGURES_DIR)

    pop_ndcg = float(comp_df.loc[comp_df["Model"] == "Popularity", "NDCG@10"].iloc[0])
    hyb_ndcg = float(comp_df.loc[comp_df["Model"] == "Hybrid", "NDCG@10"].iloc[0])
    print(comp_df[["Model", "RMSE", "MAE", "P@10", "R@10", "NDCG@10", "Coverage@10"]].to_string(index=False))
    print(f"PHASE 6 OK: best_alpha={best_alpha} pop_ndcg10={pop_ndcg:.4f} hybrid_ndcg10={hyb_ndcg:.4f}")


if __name__ == "__main__":
    main()
