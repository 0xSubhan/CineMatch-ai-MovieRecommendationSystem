# CineMatch — Complete Presentation & Viva Guide

> **Use this file to prepare your presentation and Q&A.** Everything is explained in plain, everyday English, followed by the exact technical terms, numbers, and models used in the project.

---

## 1. The 30-Second Pitch (How to Open Your Presentation)

> *"CineMatch is an **explainable hybrid movie recommendation system** built for cold-start users, natural-language search, and groups of friends. Unlike normal recommenders that act like a black box or only suggest mainstream blockbusters, CineMatch combines **5 AI techniques** (Sentence-BERT, TF-IDF, Item-Item Collaborative Filtering, SVD Matrix Factorization, and Least-Misery Group Consensus), **explains every pick in plain English**, and includes a **Hidden Gems** mode to uncover underrated films."*

---

## 2. Which AI/ML Concepts Are Used (and Which Are NOT!)

Teachers often ask: *"Is this classification? Did you handle class imbalance? What model did you train?"* Here is the exact, honest answer:

### What CineMatch IS (and what challenges it solves)
| Concept | How It Applies to CineMatch (Plain English) |
|---|---|
| **Recommender System (Not Classification)** | We are **not** doing binary/multi-class classification (like spam vs. not spam). Instead, we solve two recommender tasks: **(1) Rating Prediction** (predicting a 0.5–5.0 star score — like regression) and **(2) Top-N Ranking** (ordering the best 5 or 10 unseen movies for a user). |
| **No "Class Imbalance" — Instead, 3 Recommender Challenges** | Because this isn't classification, we don't have class imbalance. Instead, we face the three classic recommender problems:<br>1. **Matrix Sparsity (98.36%):** Out of `671 × 9,080` possible user-movie pairs, 98.36% are empty.<br>2. **Popularity Bias (Long-Tail):** A tiny handful of blockbusters get thousands of ratings while most movies get very few (`fig03_ratings_per_movie_longtail.png`).<br>3. **Cold-Start Problem:** A brand-new user has zero rating history, so traditional collaborative filtering doesn't know what they like yet. |
| **NLP & Feature Representation** | **TF-IDF** (weighted keyword/metadata vectors) + **Sentence-BERT** (`all-MiniLM-L6-v2` deep transformer embeddings, used pre-trained — no training from scratch). |
| **Collaborative Filtering (CF)** | **Item-Item kNN** (neighborhood cosine similarity on user ratings) + **SVD** (latent-factor matrix factorization). |
| **Hybrid Ensemble** | Normalizing Content and Collaborative scores to `[0, 1]` and blending them with weight $\alpha = 0.5$ tuned on validation data. |
| **Multi-User Consensus (Social Choice)** | **Average** vs. **Least Misery** aggregation in Group Mode so nobody in a friend group gets stuck with a movie they hate. |
| **Explainable AI (XAI)** | Rule/template-based attribution comparing shared directors, genres, keywords, actors, or semantic/friend match scores. |

---

## 3. Dataset & Data Cleaning (`src/cinematch/data_prep.py`)

We used **The Movies Dataset** (Kaggle, Rounak Banik), combining 5 CSV files (`movies_metadata.csv`, `credits.csv`, `keywords.csv`, `links_small.csv`, `ratings_small.csv`).

### Final Cleaned Dataset Numbers (`tab01_dataset_summary.csv`)
- **Users:** `671`
- **Movies in Catalog:** `9,080`
- **Total Ratings:** `99,808` (scale `0.5` to `5.0`, mean rating `3.543`)
- **Matrix Sparsity:** `98.36%` empty
- **Date Range:** `1995-01-09` to `2016-10-16`

### Real-World Data Traps We Fixed in Code
1. **Corrupted IDs:** `movies_metadata.csv` had 3 rows where a date string (like `1997-08-20`) was inside the `id` column → converted with `pd.to_numeric(..., errors="coerce")` and dropped invalid rows.
2. **Duplicate IDs:** Dropped duplicate movie IDs across metadata, credits, and keywords before merging.
3. **JSON-like Strings:** Columns like `genres`, `keywords`, `cast`, and `crew` were stored as text strings representing Python lists/dicts → safely parsed with `ast.literal_eval`. Extracted top `3` cast members and the `Director` from crew.
4. **ID Alignment:** Joined MovieLens `ratings_small.csv` → `links_small.csv` (`movieId` → `tmdbId`) → `movies_metadata.csv` (`id`), and gave every movie a clean integer index `idx` from `0` to `9,079`.

---

## 4. How We Split & Trained the Data (Zero Future Leakage)

### Offline Training vs. Online Web App
- **Phase 1 (Offline, run once):** Scripts `01_prepare_data.py` → `02_train_models.py` clean the data, build all matrices/embeddings/models, and save them into `models/` (~20 MB total).
- **Phase 2 (Online, Streamlit app):** The app **never retrains** at startup. It only loads the saved files in **0.70 seconds**, keeping memory low enough for free cloud hosting.

### Chronological 80 / 10 / 10 Split (`src/cinematch/evaluation.py`)
- Ratings are **sorted by timestamp** (`fig08_split_timeline.png`):
  - **First 80% → Train:** Fit models during tuning.
  - **Next 10% → Validation:** Tune the hybrid weight $\alpha \in [0, 1]$ (`fig09_alpha_curve.png`). Best $\alpha = 0.5$.
  - **Last 10% → Test:** Refit on Train+Val (90%), then evaluate **once** on the unseen future 10% for final report numbers.
- **Why not a random split?** A random split leaks future ratings into the past (e.g., training on a user's 2016 ratings to predict their 2005 ratings). Chronological splitting simulates real-world deployment.
- **No Leakage Rule:** The Popularity baseline during evaluation uses **only** fitting-set ratings (never TMDB's modern `vote_average`/`vote_count`, which include future votes).

---

## 5. Every Model Explained Simply

### 1. Popularity Baseline (`src/cinematch/models/popularity.py`)
- **What it does:** Ranks movies using IMDb's Weighted Rating formula:
  $$WR = \frac{v}{v+m} R + \frac{m}{v+m} C$$
  where $R$ = movie's average rating, $v$ = number of ratings, $C$ = global average, $m$ = 80th-percentile rating count.
- **Why it's here:** Any AI recommender must beat "just recommend the most popular classics" to prove it actually personalizes.

### 2. Content-Based Model (`src/cinematch/features.py` & `models/content.py`)
- **What it does:** Turns each movie's metadata into a sparse **TF-IDF vector** across 5 separate fields, weighted by importance:
  - `director`: weight **1.5** (highest, because directors strongly shape style — e.g., Christopher Nolan)
  - `genres`, `keywords`, `cast` (top 3 actors), `overview + tagline` (1–2 word n-grams, max 20,000 terms): weight **1.0** each
- **Combined shape:** `9,080 × 46,860` sparse L2-normalized matrix (`tfidf_matrix.npz`, only **2.1 MB**).
- **Smart Memory Design:** We **never** build a full `9,080 × 9,080` similarity table (~330 MB, which would crash 1 GB cloud servers). Instead, we compute a single movie's similarity row on demand via a sparse dot product in **~2 milliseconds**.

### 3. Item-Item Collaborative Filtering (`src/cinematch/models/collaborative.py`)
- **What it does:** *"People who liked Movie A also liked Movie B."*
- **How it works:** Builds a **user-mean-centered** sparse item × user rating matrix (`item_user.npz`). Subtracting each user's average rating fixes harsh vs. generous raters. Predictions use the user's top `k = 30` most similar rated items with **shrinkage regularization** (`shrinkage = 5.0` for ranking, `1.0` for cold-start profiles) so a single accidental co-rating doesn't beat strong multi-movie evidence.

### 4. SVD Matrix Factorization (`src/cinematch/models/collaborative.py`)
- **What it does:** Learns **50 hidden ("latent") taste dimensions** for every user and every movie using `scikit-surprise` `SVD` (with a `scipy.sparse.linalg.svds` `BiasedSVD` fallback built into the code).
- **Prediction formula:** Global mean + user bias + movie bias + dot product of user & movie 50-D latent vectors.
- **Unseen Users/Items Fallback:** If a user or movie wasn't in the training window, rating prediction falls back cleanly: *item mean → user mean → global mean*.

### 5. Hybrid Model (`src/cinematch/models/hybrid.py`)
- **What it does:** Combines Content and Collaborative Filtering so they cover each other's weaknesses (CF lacks cold-start item info; Content misses crowd quality signals).
- **Formula:**
  $$\text{score} = \alpha \cdot \text{norm}(\text{Content}) + (1 - \alpha) \cdot \text{norm}(\text{CF})$$
- **Why normalize first?** Content cosine similarities lie around `0.0–0.6`, whereas predicted ratings lie in `0.5–5.0`. Min-max normalizing both to `[0, 1]` puts them on the same scale before blending at tuned $\alpha = 0.5$.

### 6. Sentence-BERT Semantic Search (`src/cinematch/models/semantic_search.py`)
- **What it does:** Lets users search by *vibe, mood, or plot description* even if none of their exact words appear in the movie title or overview.
- **Model:** Pre-trained `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense embeddings).
- **How it works:** Offline, we encoded all `9,080` movie plots into `models/sbert_embeddings.npy` (`9,080 × 384`, 14 MB). At query time, the encoder loads lazily once, embeds the user's search sentence, and takes a fast cosine dot product against all 9,080 vectors.

---

## 6. How Each App Feature Works End-to-End

| Feature | User Input | Behind the Scenes | Output |
|---|---|---|---|
| **A. Search by Description** | Free text, e.g. *"a slow, emotional film about friendship"* | Sentence-BERT encodes query → dot product with 9,080 precomputed embeddings → quality gate (`vote_count >= 10`) | Top-K movies + semantic similarity reason |
| **B. Similar to a Movie** | Pick 1 movie (e.g. *The Dark Knight*) | Sparse TF-IDF cosine similarity (`sim_vector`) across director, genres, keywords, cast, plot | Top-K similar movies + shared attributes |
| **C. Create My Profile** *(Cold-Start)* | Rate 5–10 movies (`0.5–5.0★`) in-session | Builds temporary weighted TF-IDF profile vector + runs `ItemItemCF.score_from_ratings` → blends with Hybrid ($\alpha = 0.5$) + aggregates rating-weighted Top Genres/Directors/Actors | Top-K picks + Taste Profile bars + reasons |
| **D. Group Mode** *(Headline Feature)* | 2–6 friends, 1 favourite movie each | For each friend, blends TF-IDF + Item-Item CF similarity (`β = 0.5`), min-max normalizes each friend to `[0, 1]` so everyone has equal say, then aggregates via **Average** (mean) or **Least Misery** (min across friends) | Top-5 consensus picks + per-friend match % + Fairness Verdict (*Balanced / Mostly fair / Uneven*) |
| **E. Explainability ("Why this?")** | Any recommended movie + seeds | Compares director, genres, top 3 shared keywords, shared cast, and closest liked movie; falls back gracefully if none overlap | Non-empty human-readable reason (100% coverage; 84% cite concrete attributes) |
| **F. Hidden Gems Toggle** | Toggle ON + slider $\lambda \in [0, 1]$ | Screens top 200 candidates for quality (`vote_count >= 30`, `vote_average >= 6.5`), then re-ranks by: $\text{rel}_{\text{norm}} - \lambda \cdot \text{norm}(\log(1 + \text{vote\_count}))$ | Surfaces critically acclaimed lesser-known films |

*(Bonus UI detail: Because many 2017 Kaggle TMDB poster URLs now return HTTP 404, `src/cinematch/posters.py` checks TMDB first and automatically falls back to IMDb's public CDN in parallel threads with caching, plus a custom dark-cinema fallback card if offline.)*

---

## 7. Key Evaluation Results to Show in Your Slides

### Model Comparison on Unseen Test Split (`tab02_model_comparison.csv`)
| Model | RMSE ↓ | MAE ↓ | NDCG@10 ↑ | Catalog Coverage@10 ↑ | Avg Popularity@10 |
|---|---:|---:|---:|---:|---:|
| Popularity | 1.0878 | 0.8491 | 0.0221 | 0.44% | 110.9 ratings |
| Content (TF-IDF) | 1.0502 | 0.8120 | 0.0033 | 1.64% | 14.3 ratings |
| Item-Item CF | 1.0505 | 0.8106 | **0.0435** | **2.07%** | 38.6 ratings |
| SVD (50 factors) | 1.0528 | 0.8147 | 0.0237 | 0.94% | 67.0 ratings |
| **Hybrid ($\alpha=0.5$)** | **1.0483** | **0.8091** | **0.0234** | **1.52%** | **49.9 ratings** |

**What to highlight on this slide:**
1. **Hybrid achieves the lowest rating error** (`RMSE = 1.0483`, `MAE = 0.8091`) of all 5 models.
2. **Hybrid beats Popularity on NDCG@10** (`0.0234` vs `0.0221`), **cuts popularity bias in half** (`49.9` vs `110.9`), and achieves **3.4× higher catalog coverage** (`1.52%` vs `0.44%`).
3. **Item-Item CF shines on Top-N ranking** (`NDCG@10 = 0.0435`, `Coverage = 2.07%`) once shrinkage regularization stops noisy 1-rating movies from dominating.
4. **Why is NDCG@10 around 0.02–0.04?** Under a strict chronological split, 85.6–88.6% of test ratings come from brand-new users, leaving 21 returning eligible users who each have only a few held-out positive movies out of 9,080 candidates — and **relative rankings** cleanly distinguish the models.

### Group Mode Simulation (`tab04_group_results.csv`, 300 random groups per size)
- For **3-person groups**, **Least Misery** more than **doubles** the worst-off friend's similarity (`0.091` vs `0.040` for Average and `0.028` for Popularity) and slashes score spread from `0.328` down to `0.053` — making **99.3%** of groups satisfy every friend above threshold (vs. only `31.3%` for Average).

### Hidden Gems Trade-off (`tab05_gems_results.csv`)
- Increasing $\lambda$ from `0.0` to `0.6` drops the average popularity (`vote_count`) of recommended movies from **1,337 → 553** and boosts the **Long-Tail Share** from **56.7% → 82.9%**, letting users deliberately discover hidden gems.

---

## 8. 5-Minute Live Demo Script

1. **Search by Description:** Click `"a slow, emotional film about friendship"` → point out semantic matches (*Paper Moon*, *Beaches*) even though the word "friendship" isn't in the title, and read the **"Why this?"** explanation.
2. **Similar to a Movie:** Select *The Dark Knight* → show shared director (*Christopher Nolan*) and themes (*gotham city, imax*). Toggle **💎 Hidden Gems** ON → watch lesser-known Nolan/thriller films like *Following* move up.
3. **Create My Profile:** Rate 6 movies (e.g. *The Matrix, Inception, Interstellar, Toy Story, Titanic, The Godfather*) → show the **Taste Profile** bars and personalized hybrid picks.
4. **Group Mode:** Pick 3 friends (*Toy Story*, *The Godfather*, *Inception*) and check **"Compare both"** → point out how *Average* has high spread (`Uneven`) while *Least Misery* raises the worst-off friend's score and achieves a `Balanced` fairness verdict.

---

## 9. Likely Viva / Presentation Questions & Short Answers

1. **Q: Did you train Sentence-BERT or a neural network from scratch?**
   - **A:** No — we used the pre-trained `all-MiniLM-L6-v2` Sentence-BERT model to compute 384-D embeddings once offline (`~3 min` on CPU for 9,080 movies) and focused our training/tuning on TF-IDF weighting, Item-Item CF, 50-factor SVD, and Hybrid $\alpha$ tuning.
2. **Q: Why didn't you use a simple train/test random split?**
   - **A:** Random splits leak future information into the past. Sorting by timestamp (`80% train / 10% val / 10% test`) ensures we never predict past behavior from future ratings and never use modern TMDB vote counts in baseline evaluation.
3. **Q: How do you handle a new user with no ratings?**
   - **A:** Three ways: (1) *Search by Description* and *Similar to a Movie* need zero user history, (2) *Create My Profile* builds a temporary in-session hybrid profile from just 5 ratings, and (3) unseen users in batch evaluation fall back cleanly via item mean → user mean → global mean.
4. **Q: Why does the Streamlit app run smoothly on only 1 GB RAM?**
   - **A:** Because we never build a dense `9,080 × 9,080` similarity matrix (~330 MB). All TF-IDF and Item-Item CF similarities are computed per query using sparse matrix-vector dot products in `< 25 ms`, and all models are pre-trained offline (~20 MB total).
5. **Q: What happens if `Least Misery` lowers the group's average score slightly?**
   - **A:** That is the exact fairness trade-off shown in `fig16_group_fairness.png`: sacrificing a small amount of average similarity prevents one person from getting a terrible recommendation (`Spread` drops by ~6×).
