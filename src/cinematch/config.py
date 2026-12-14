"""Single source of truth for CineMatch paths, seeds, and hyperparameters."""

from pathlib import Path

# Reproducibility
SEED: int = 42

# Project directory paths
ROOT_DIR: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = ROOT_DIR / "models"
TFIDF_FIELDS_DIR: Path = MODELS_DIR / "tfidf_fields"
REPORTS_DIR: Path = ROOT_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
TABLES_DIR: Path = REPORTS_DIR / "tables"

# Raw dataset contract
KAGGLE_DATASET_URL: str = "https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset"
REQUIRED_RAW_FILES: tuple[str, ...] = (
    "movies_metadata.csv",
    "credits.csv",
    "keywords.csv",
    "links_small.csv",
    "ratings_small.csv",
)

# Feature engineering & embeddings
SBERT_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
FIELD_WEIGHTS: dict[str, float] = {
    "genres": 1.0,
    "keywords": 1.0,
    "cast": 1.0,
    "director": 1.5,
    "overview": 1.0,
}
TOP_CAST: int = 3

# Model hyperparameters
SVD_FACTORS: int = 50
ITEM_KNN_K: int = 30
DEFAULT_ALPHA: float = 0.5

# Filtering & quality gates
MIN_VOTES_REC: int = 10
QUALITY_MIN_RATINGS: int = 5
QUALITY_MIN_VOTE_AVG: float = 5.5

# Hidden Gems
GEMS_MIN_VOTES: int = 30
GEMS_MIN_RATING: float = 6.5
DEFAULT_LAMBDA: float = 0.3
GEMS_CANDIDATE_POOL: int = 200

# Group Mode
GROUP_MIN: int = 2
GROUP_MAX: int = 6
GROUP_BETA: float = 0.5
FAIRNESS_BALANCED_SPREAD: float = 0.15
FAIRNESS_MOSTLY_FAIR_SPREAD: float = 0.30

# Supervised Like Classifier
LIKED_RATING_THRESHOLD: float = 4.0
CLASSIFIER_SHRINKAGE_M: float = 10.0
CLASSIFIER_CV_FOLDS: int = 5
LIKE_PROB_LIKELY: float = 0.65
LIKE_PROB_MAYBE: float = 0.45
