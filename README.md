# CineMatch

An Explainable Hybrid Movie Recommendation System with Natural-Language Search and Group Mode (BSSE Semester 5 AI Project, Lahore Garrison University).

## Features
- **Search by Description**: Semantic search over movie plots using Sentence-BERT (`all-MiniLM-L6-v2`).
- **Similar to a Movie I Like**: Content-based similarity over weighted TF-IDF fields (genres, keywords, cast, director, overview).
- **Create My Profile**: Cold-start temporary profile from 5–10 movie ratings using hybrid content + item-item collaborative filtering, plus a taste profile breakdown.
- **Group Mode**: Multi-user movie recommendations supporting *Average* and *Least Misery* strategies with fairness metrics.
- **Explanations & Hidden Gems**: Human-readable reasons for every recommendation and an optional popularity-penalised re-ranker.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Run Order

1. Place the 5 Kaggle CSVs from [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) in `data/raw/`:
   - `movies_metadata.csv`
   - `credits.csv`
   - `keywords.csv`
   - `links_small.csv`
   - `ratings_small.csv`
2. Prepare data: `python scripts/01_prepare_data.py`
3. Train offline models: `python scripts/02_train_models.py`
4. Evaluate models: `python scripts/03_evaluate.py`
5. Run group & hidden gems analysis: `python scripts/04_group_gems_analysis.py`
6. Launch web app: `streamlit run streamlit_app.py`

## Team TODO (Manual Steps)
- [ ] Download the 5 Kaggle CSVs into `data/raw/`.
- [ ] Create/push GitHub repository and connect to Streamlit Community Cloud.
- [ ] Export `CineMatch_Architecture.drawio` to PNG and assemble final report & slides using `reports/figures/` and `reports/tables/`.
- [ ] Add team member names to this README and the Streamlit app footer.
