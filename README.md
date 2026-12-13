# CineMatch

An Explainable Hybrid Movie Recommendation System with Natural-Language Search and Group Mode (BS Software Engineering, Semester 5 AI Project — Lahore Garrison University).

## Features
- **Search by Description (P0):** Natural-language semantic search powered by Sentence-BERT (`sentence-transformers/all-MiniLM-L6-v2`).
- **Similar to a Movie I Like (P0):** Content-based similarity over weighted TF-IDF matrices (`genres`, `keywords`, `cast`, `director`, `overview`).
- **Create My Profile (P0/P1):** Cold-start temporary profile from 5–10 movie ratings blending content similarity and Item-Item CF, with a Taste Profile chart.
- **Group Mode (P0/P1):** Multi-user recommendations for 2–6 friends supporting *Least Misery* and *Average* aggregation with fairness metrics.
- **Explanations (P0):** Template-based human-readable reasons citing shared directors, genres, keywords, cast, or semantic/friend scores.
- **Hidden Gems (P1):** Optional popularity-penalised re-ranker (`rel_norm - λ * pop_norm`) surfacing critically acclaimed lesser-known films.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Run Order

1. Place the 5 Kaggle CSVs from [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) in `data/raw/`:
   `movies_metadata.csv`, `credits.csv`, `keywords.csv`, `links_small.csv`, `ratings_small.csv`.
2. Prepare dataset & EDA figures:
   ```bash
   python scripts/01_prepare_data.py
   ```
3. Train offline models & build embeddings (`models/`):
   ```bash
   python scripts/02_train_models.py
   ```
4. Run chronological evaluation (80/10/10), tune $\alpha$, and run ablation studies:
   ```bash
   python scripts/03_evaluate.py
   ```
5. Run Group Mode & Hidden Gems analysis:
   ```bash
   python scripts/04_group_gems_analysis.py
   ```
6. Run tests:
   ```bash
   pytest tests/ -v
   ```
7. Launch the Streamlit app:
   ```bash
   streamlit run streamlit_app.py
   ```

## Evaluation Results (Chronological Test Split)

Dataset: **671 users**, **9,080 movies**, **99,808 ratings** (**98.36% sparsity**). Hybrid $\alpha = 0.5$ tuned on Validation (`NDCG@10`).

| Model | RMSE | MAE | P@10 | R@10 | NDCG@10 | Coverage@10 |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | 1.0878 | 0.8491 | 0.0238 | 0.0125 | 0.0221 | 0.0044 |
| Content | 1.0502 | 0.8120 | 0.0048 | 0.0034 | 0.0033 | 0.0164 |
| Item-Item CF | 1.0505 | 0.8106 | **0.0381** | **0.0196** | **0.0435** | **0.0207** |
| SVD | 1.0528 | 0.8147 | 0.0190 | 0.0067 | 0.0237 | 0.0094 |
| Hybrid ($\alpha=0.5$) | **1.0483** | **0.8091** | 0.0190 | 0.0048 | 0.0234 | 0.0152 |

## Repository Structure

```
cinematch/
├── app/streamlit_app.py        # Streamlit UI
├── streamlit_app.py            # Root entrypoint for hosting
├── data/processed/             # movies.pkl, ratings.pkl
├── models/                     # Pre-trained TF-IDF, Item-Item CF, SVD, SBERT embeddings, meta.json
├── notebooks/                  # Executed report-ready Jupyter notebooks (01–04)
├── reports/
│   ├── figures/                # fig01–fig19 (dpi=200)
│   └── tables/                 # tab01–tab06 CSVs
├── scripts/                    # 01_prepare_data -> 02_train_models -> 03_evaluate -> 04_group_gems_analysis
├── src/cinematch/              # Core library + CineMatch facade (engine.py)
└── tests/                      # pytest suite
```

## Team TODO (Manual Steps Remaining)
- [ ] Add team member names to this README and `app/streamlit_app.py` footer.
- [ ] Push repository to GitHub and connect to **Streamlit Community Cloud** (or Hugging Face Spaces), then add the deployed URL here.
- [ ] Export `CineMatch_Architecture.drawio` to PNG via diagrams.net and compile the final project report & presentation slides using `reports/figures/` and `reports/tables/`.
