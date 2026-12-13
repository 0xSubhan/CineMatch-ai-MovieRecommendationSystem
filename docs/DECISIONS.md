# Architectural & Implementation Decisions

- Phase 0: Added `pyproject.toml` for editable install (`pip install -e .`) so `import cinematch` works from repo root, scripts, notebooks, and Streamlit app.
- Phase 0: Used Python 3.12 (oldest available on host) with `numpy<2`, CPU-only `torch`, and `scikit-surprise==1.1.5` (installed cleanly from prebuilt wheel).
- Phase 1: Standardized `ratings.pkl` movie index column name to `idx` (matching `movies.pkl` and the Section 5 output schema).
- Phase 5: Added similarity shrinkage (`reg=1.0`) and uniform-rating anchor (`2.5`) in `ItemItemCF.score_from_ratings` so temporary cold-start profiles differentiate item match strength even when all rated movies share the same rating.
- Phase 6: Applied `shrinkage=5.0` in `ItemItemCF.predict_user` (preventing 1-cooccurrence noise from saturating top-10 rankings) and kept `HybridModel.score` symmetric (`alpha * c_norm + (1 - alpha) * cf_norm`) during evaluation so unrated items do not bypass the collaborative weighting; tuned `alpha=0.5` on validation, achieving `Hybrid NDCG@10 = 0.0234 > Popularity NDCG@10 = 0.0221` and best test `RMSE = 1.0483`.
- Phase 8: Kept `scikit-surprise` optional (not pinned in `requirements.txt`) so cloud hosting deploys smoothly; `requirements.lock.txt` records the exact local environment.
- Post-v1.0 UI Polish: Added `src/cinematch/posters.py` with concurrent TMDB-check + IMDb suggestion CDN fallback (because many 2017 Kaggle TMDB poster hashes return HTTP 404) and redesigned `app/streamlit_app.py` + `.streamlit/config.toml` with a dark-cinema 2-column card layout.
- Post-v1.0 Deploy Fix: Split dev/notebook tools into `requirements-dev.txt`, kept `requirements.txt` runtime-only with `--extra-index-url https://download.pytorch.org/whl/cpu` and unpinned `numpy`/`pyarrow` for Python 3.13 cloud builds, and added `sys.path` setup in `streamlit_app.py` and `app/streamlit_app.py`.
