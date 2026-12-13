# Architectural & Implementation Decisions

- Phase 0: Added `pyproject.toml` for editable install (`pip install -e .`) so `import cinematch` works from repo root, scripts, notebooks, and Streamlit app.
- Phase 0: Used Python 3.12 (oldest available on host) with `numpy<2`, CPU-only `torch`, and `scikit-surprise==1.1.5` (installed cleanly from prebuilt wheel).
- Phase 1: Standardized `ratings.pkl` movie index column name to `idx` (matching `movies.pkl` and the Section 5 output schema).
