"""Public CineMatch facade API consumed by the Streamlit app and scripts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from cinematch import config
from cinematch.classifier import LikeClassifierBundle, predict_like as _clf_predict_like, verdict_from_prob
from cinematch.explain import explain_recommendation
from cinematch.features import load_tfidf_matrix
from cinematch.gems import quality_gate_mask, rerank_hidden_gems
from cinematch.group import score_group
from cinematch.models.collaborative import ItemItemCF
from cinematch.models.content import ContentModel
from cinematch.models.semantic_search import SemanticSearch
from cinematch.profile import recommend_from_profile


@dataclass
class Rec:
    """Single movie recommendation returned by any CineMatch mode."""

    idx: int
    tmdb_id: int
    title: str
    year: int | None
    genres: list[str]
    score: float
    reason: str
    poster_url: str | None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class GroupResult:
    """Output of Group Mode recommendation."""

    recs: list[Rec]
    strategy: str
    fairness: dict[str, Any]


@dataclass
class ProfileResult:
    """Output of Create-My-Profile recommendation."""

    recs: list[Rec]
    taste: dict[str, pd.DataFrame] | None


def _format_title_label(row: pd.Series) -> str:
    yr = row["year"]
    if pd.notna(yr):
        return f"{row['title']} ({int(yr)})"
    return str(row["title"])


def _poster_url(poster_path: Any) -> str | None:
    p = str(poster_path or "").strip()
    if p.startswith("/"):
        return f"https://image.tmdb.org/t/p/w185{p}"
    return None


class CineMatch:
    """Unified recommendation facade loading pre-trained models from disk."""

    def __init__(
        self,
        movies: pd.DataFrame,
        content: ContentModel,
        item_cf: ItemItemCF,
        sbert: SemanticSearch,
        alpha: float = config.DEFAULT_ALPHA,
        like_classifier: LikeClassifierBundle | None = None,
    ) -> None:
        self.movies = movies
        self.content = content
        self.item_cf = item_cf
        self.sbert = sbert
        self.alpha = float(alpha)
        self.like_classifier = like_classifier
        self._quality_mask = quality_gate_mask(movies)
        self._labels = [_format_title_label(movies.iloc[i]) for i in range(len(movies))]
        self._titles_lower = [str(t).lower() for t in movies["title"]]

    @classmethod
    def load(cls, models_dir: Path = config.MODELS_DIR) -> "CineMatch":
        """Load processed catalog and offline-trained model artifacts without retraining."""
        movies = pd.read_pickle(config.PROCESSED_DATA_DIR / "movies.pkl")
        content = ContentModel(load_tfidf_matrix(models_dir))
        item_cf = joblib.load(models_dir / "item_cf.pkl")
        sbert = SemanticSearch.load(models_dir / "sbert_embeddings.npy", config.SBERT_MODEL)
        clf_path = models_dir / "like_classifier.pkl"
        like_classifier = joblib.load(clf_path) if clf_path.is_file() else None
        meta_path = models_dir / "meta.json"
        alpha = config.DEFAULT_ALPHA
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            alpha = float(meta.get("alpha", config.DEFAULT_ALPHA))
        return cls(
            movies=movies,
            content=content,
            item_cf=item_cf,
            sbert=sbert,
            alpha=alpha,
            like_classifier=like_classifier,
        )

    def _make_rec(self, idx: int, score: float, reason: str, extra: dict[str, Any] | None = None) -> Rec:
        row = self.movies.iloc[idx]
        yr = int(row["year"]) if pd.notna(row["year"]) else None
        return Rec(
            idx=int(idx),
            tmdb_id=int(row["tmdb_id"]),
            title=str(row["title"]),
            year=yr,
            genres=list(row["genres"] or []),
            score=float(np.clip(score, 0.0, 1.0)),
            reason=reason,
            poster_url=_poster_url(row["poster_path"]),
            extra=extra or {},
        )

    def movie_info(self, idx: int) -> dict[str, Any]:
        """Return display metadata for movie ``idx``."""
        if not 0 <= idx < len(self.movies):
            raise ValueError(f"Invalid movie index {idx}.")
        row = self.movies.iloc[idx]
        return {
            "idx": int(idx),
            "label": self._labels[idx],
            "title": str(row["title"]),
            "year": int(row["year"]) if pd.notna(row["year"]) else None,
            "genres": list(row["genres"] or []),
            "director": str(row["director"] or ""),
            "cast": list(row["cast"] or []),
        }

    def search_titles(self, query: str, limit: int = 20) -> list[tuple[int, str]]:
        """Search movie titles for UI pickers, prioritising prefix matches and popularity."""
        q = (query or "").strip().lower()
        if not q:
            return self.popular_for_rating(n=limit)
        matches = []
        votes = self.movies["vote_count"].to_numpy(dtype=float)
        for idx, t_low in enumerate(self._titles_lower):
            if q in t_low:
                prefix_bonus = 1 if t_low.startswith(q) else 0
                matches.append((prefix_bonus, votes[idx], idx))
        matches.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [(idx, self._labels[idx]) for _, _, idx in matches[:limit]]

    def popular_for_rating(self, n: int = 1500) -> list[tuple[int, str]]:
        """Return top ``n`` well-known movies ordered by rating count for UI pickers."""
        n_rat = self.movies["n_ratings"].to_numpy(dtype=float)
        votes = self.movies["vote_count"].to_numpy(dtype=float)
        rank_key = n_rat * 1000.0 + votes
        order = np.argsort(-rank_key)[:n]
        return [(int(i), self._labels[int(i)]) for i in order]

    def search(self, text: str, k: int = 10, gems: bool = False, lam: float = 0.3) -> list[Rec]:
        """Feature A: Natural-language semantic search via Sentence-BERT."""
        if not 1 <= k <= 50:
            raise ValueError("Number of results k must be between 1 and 50.")
        raw_scores = self.sbert.score_all(text)
        cand_idxs = np.where(self._quality_mask)[0]
        order = np.argsort(-raw_scores[cand_idxs])
        if gems:
            pool = min(config.GEMS_CANDIDATE_POOL, len(order))
            top_pos = order[:pool]
            ranked = rerank_hidden_gems(cand_idxs[top_pos], raw_scores[cand_idxs[top_pos]], self.movies, k=k, lam=lam)
        else:
            ranked = [(int(cand_idxs[p]), float(raw_scores[cand_idxs[p]])) for p in order[:k]]

        recs = []
        for idx, disp_score in ranked:
            sbert_sc = float(raw_scores[idx])
            reason = explain_recommendation(idx, self.movies, mode="search", search_score=sbert_sc)
            recs.append(self._make_rec(idx, disp_score, reason, extra={"sbert_score": sbert_sc}))
        return recs

    def similar(self, idx: int, k: int = 10, gems: bool = False, lam: float = 0.3) -> list[Rec]:
        """Feature B: Content-based recommendations similar to movie ``idx``."""
        if not 0 <= int(idx) < len(self.movies):
            raise ValueError(f"Please select a valid movie (invalid index {idx}).")
        if not 1 <= k <= 50:
            raise ValueError("Number of results k must be between 1 and 50.")
        idx = int(idx)
        sims = self.content.sim_vector(idx)
        mask = self._quality_mask.copy()
        mask[idx] = False
        cand_idxs = np.where(mask)[0]
        order = np.argsort(-sims[cand_idxs])

        if gems:
            pool = min(config.GEMS_CANDIDATE_POOL, len(order))
            top_pos = order[:pool]
            ranked = rerank_hidden_gems(cand_idxs[top_pos], sims[cand_idxs[top_pos]], self.movies, k=k, lam=lam)
        else:
            ranked = [(int(cand_idxs[p]), float(sims[cand_idxs[p]])) for p in order[:k]]

        recs = []
        for rec_idx, disp_score in ranked:
            sim_val = float(sims[rec_idx])
            reason = explain_recommendation(
                rec_idx, self.movies, seed_idxs=[idx], seed_sims={idx: sim_val}, mode="similar"
            )
            recs.append(self._make_rec(rec_idx, disp_score, reason, extra={"content_sim": sim_val}))
        return recs

    def profile(
        self, ratings: dict[int, float], k: int = 10, gems: bool = False, lam: float = 0.3
    ) -> ProfileResult:
        """Feature C: Cold-start recommendations from 3-10 temporary movie ratings."""
        if not 1 <= k <= 50:
            raise ValueError("Number of results k must be between 1 and 50.")
        ranked, liked, taste, warnings = recommend_from_profile(
            ratings,
            self.movies,
            self.content,
            self.item_cf,
            alpha=self.alpha,
            k=k,
            gems=gems,
            lam=lam,
        )
        liked_sims = {s: self.content.sim_vector(s) for s in liked}
        recs = []
        for rec_idx, score in ranked:
            seed_sim_map = {s: float(liked_sims[s][rec_idx]) for s in liked}
            reason = explain_recommendation(
                rec_idx, self.movies, seed_idxs=liked, seed_sims=seed_sim_map, mode="profile"
            )
            extra: dict[str, Any] = {"warnings": warnings}
            if self.like_classifier is not None:
                prob, _ = _clf_predict_like(
                    self.like_classifier, ratings, rec_idx, self.movies, self.content.matrix, self.item_cf
                )
                extra["like_prob"] = prob
            recs.append(self._make_rec(rec_idx, score, reason, extra=extra))
        return ProfileResult(recs=recs, taste=taste)

    def predict_like(self, ratings: dict[int, float], idx: int) -> dict[str, Any]:
        """Feature E: Predict like probability, verdict, and plain-English reasons."""
        if self.like_classifier is None:
            raise ValueError("Like classifier model is not loaded. Run scripts/05_train_classifier.py first.")
        if not ratings:
            raise ValueError("Please rate at least 5 movies in Create My Profile before checking predictions.")
        n_items = len(self.movies)
        idx_i = int(idx)
        if not 0 <= idx_i < n_items:
            raise ValueError(f"Please select a valid movie (invalid index {idx_i}).")
        clean: dict[int, float] = {}
        for m_idx, r_val in ratings.items():
            mi, rf = int(m_idx), float(r_val)
            if not 0 <= mi < n_items:
                raise ValueError(f"Invalid movie index {mi} in ratings.")
            if not 0.5 <= rf <= 5.0:
                raise ValueError(f"Ratings must be between 0.5 and 5.0, got {rf}.")
            clean[mi] = rf

        prob, reasons = _clf_predict_like(
            self.like_classifier, clean, idx_i, self.movies, self.content.matrix, self.item_cf
        )
        return {"prob": prob, "verdict": verdict_from_prob(prob), "reasons": reasons}

    def group(
        self,
        picks: dict[str, int],
        strategy: str = "least_misery",
        k: int = 5,
        gems: bool = False,
        lam: float = 0.3,
    ) -> GroupResult:
        """Feature D: Group Mode recommendations for 2-6 friends."""
        if not 1 <= k <= 20:
            raise ValueError("Number of results k must be between 1 and 20.")
        ranked, fairness, warnings = score_group(
            picks,
            self.movies,
            self.content,
            self.item_cf,
            strategy=strategy,
            k=k,
            gems=gems,
            lam=lam,
        )
        seed_idxs = list(picks.values())
        recs = []
        for rec_idx, score, per_friend in ranked:
            reason = explain_recommendation(
                rec_idx, self.movies, seed_idxs=seed_idxs, mode="group", per_friend=per_friend
            )
            vals = list(per_friend.values())
            extra = {
                "per_friend": per_friend,
                "min": float(min(vals)),
                "spread": float(max(vals) - min(vals)),
                "warnings": warnings,
            }
            recs.append(self._make_rec(rec_idx, score, reason, extra=extra))
        return GroupResult(recs=recs, strategy=strategy, fairness=fairness)
