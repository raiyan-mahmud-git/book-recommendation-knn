# Book Recommendation Engine

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://<your-app-name>.streamlit.app)
[![CI](https://github.com/raiyan-mahmud-git/book-recommendation-knn/actions/workflows/ci.yml/badge.svg)](https://github.com/raiyan-mahmud-git/book-recommendation-knn/actions/workflows/ci.yml)

A collaborative-filtering and hybrid book recommender built on the [Book-Crossings dataset](https://cdn.freecodecamp.org/project-data/books/book-crossings.zip), upgraded from the freeCodeCamp Machine Learning KNN baseline into a modular Python package, CLI, offline evaluation suite, and free-tier Streamlit web app.

> **Demo:** *Replace `<your-app-name>` above after deploying on Streamlit Community Cloud, and drop a screenshot or GIF in `docs/`.*

---

## Model Comparison (Offline Evaluation)

Evaluated via leave-one-out (`k=10`, `seed=42`, **879** users with at least 2 ratings in the `667 × 888` `weighted_implicit` + edition-merged matrix):

| Model | Hit@10 | Recall@10 | NDCG@10 | Catalog Coverage | Popularity Bias | Fit + Eval Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `popularity` | 0.0853 | 0.0853 | 0.0476 | 0.0465 | 0.6064 | 0.25 s |
| `knn_cosine` | 0.1160 | 0.1160 | 0.0659 | 0.7961 | 0.3361 | 24.52 s |
| `adjusted_cosine` | 0.0592 | 0.0592 | 0.0351 | 0.9535 | 0.1790 | 21.98 s |
| `svd_knn` | 0.0887 | 0.0887 | 0.0492 | 0.9250 | 0.2099 | 15.99 s |
| **`hybrid` (`w=0.75`)** | **0.1274** | **0.1274** | **0.0705** | **0.8261** | **0.3166** | **17.01 s** |

- **`hybrid` wins** on Hit@10, Recall@10, and NDCG@10 by combining reader co-rating overlap with author matching and title TF-IDF.
- **`adjusted_cosine`** has the highest catalog coverage (`95.4%`) and lowest popularity bias (`0.179`), but mean-centering turns `2.0`-weighted implicit reads negative, hurting accuracy.

---

## How It Works (Worked 3-User Cosine Similarity Example)

Each book is represented as a sparse vector of user ratings. Consider 3 readers (`U1`, `U2`, `U3`) and 3 books:

| Book | U1 | U2 | U3 |
| --- | ---: | ---: | ---: |
| *The Da Vinci Code* | 9 | 8 | 0 |
| *Angels & Demons* | 8 | 9 | 0 |
| *Harry Potter* | 0 | 2 | 10 |

Cosine similarity measures the angle between two book vectors, ignoring magnitude:

$$\text{sim}(A, B) = \frac{A \cdot B}{\|A\|\,\|B\|}$$

- ***The Da Vinci Code* vs. *Angels & Demons*:**
  - Dot product: $9(8) + 8(9) + 0(0) = 144$
  - Norms: $\sqrt{9^2 + 8^2} = \sqrt{145} \approx 12.04$
  - Similarity: $\frac{144}{145} \approx 0.993$ (cosine distance $= 1 - 0.993 = 0.007$)
- ***The Da Vinci Code* vs. *Harry Potter*:**
  - Dot product: $9(0) + 8(2) + 0(10) = 16$
  - Norms: $\sqrt{145} \approx 12.04$, $\sqrt{2^2 + 10^2} = \sqrt{104} \approx 10.20$
  - Similarity: $\frac{16}{12.04 \times 10.20} \approx 0.130$

Because `U1` and `U2` rated both Dan Brown books similarly, *Angels & Demons* sits right next to *The Da Vinci Code*, while *Harry Potter* is far away.

---

## Installation & Usage

### 1. Clone and install

```bash
git clone https://github.com/raiyan-mahmud-git/book-recommendation-knn.git
cd book-recommendation-knn
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"
```

### 2. Download the dataset (optional for local dev/eval; not needed for Streamlit app)

```bash
python scripts/download_data.py
```

This downloads and extracts `BX-Books.csv`, `BX-Book-Ratings.csv`, and `BX-Users.csv` into `data/` (gitignored).

### 3. Run the CLI

```bash
# Single book (fuzzy-matched) with SVD + 10 results
python -m bookrec recommend "where the heart is" -k 10 --model svd

# Multiple liked books (averaged profile vector) with Hybrid
python -m bookrec recommend "davinci code" "harry potter chamber secrets" -k 5 --model hybrid

# Search catalog titles
python -m bookrec search "harry potter" -k 5
```

### 4. Run the Streamlit web app

```bash
streamlit run app/streamlit_app.py
```

To rebuild the precomputed artifacts (`app/artifacts/`, `262.1 KB` total) after changing preprocessing settings:

```bash
python scripts/build_artifacts.py
```

### 5. Run tests and linting

```bash
ruff check src tests scripts app
pytest -v
```

---

## Project Structure

```text
.
├── .github/workflows/ci.yml        # GitHub Actions CI (ruff + pytest)
├── .streamlit/config.toml          # Streamlit light/dark theme config
├── app/
│   ├── artifacts/                  # Precomputed sparse matrix, metadata, SVD embeddings (262 KB)
│   └── streamlit_app.py            # Streamlit Community Cloud entrypoint
├── data/                           # Raw Book-Crossings CSVs + local cache (gitignored)
├── notebooks/
│   └── fcc_book_recommendation_knn.ipynb
├── scripts/
│   ├── build_artifacts.py          # Offline preprocessor for app/artifacts/
│   ├── compare_stage2.py           # Explicit/implicit, edition merge & cache benchmark
│   ├── compare_stage3.py           # 5-model qualitative comparison
│   ├── download_data.py            # Cross-platform dataset downloader
│   └── evaluate_stage4.py          # Leave-one-out evaluation runner
├── src/bookrec/
│   ├── cli.py                      # argparse + rich CLI
│   ├── data.py                     # CSV loading, rating semantics, edition merging
│   ├── eval.py                     # Hit@K, Recall@K, NDCG@K, coverage, popularity bias
│   ├── matrix.py                   # Direct CSR matrix builder, user-centering, npz cache
│   ├── model.py                    # Popularity, KNN, Adjusted Cosine, SVD+KNN, Hybrid
│   ├── recommend.py                # Query logic + freeCodeCamp get_recommends() wrapper
│   └── search.py                   # difflib fuzzy title search
├── tests/
│   ├── test_fcc_baseline.py        # freeCodeCamp regression test (skips if raw CSVs absent)
│   ├── test_metrics.py             # Hand-computed metric unit tests
│   ├── test_models.py              # Fixture neighbor, self-exclusion, error, profile tests
│   └── test_streamlit_app.py       # Streamlit AppTest UI & error-state tests
├── pyproject.toml                  # Package metadata, pytest, ruff, black config
├── requirements.txt                # Minimal pinned runtime deps for Streamlit Cloud
└── runtime.txt                     # Python 3.12 pin for Streamlit Cloud
```

---

## Limitations & Free-Tier Deployment Notes

- **Cold start (`200/100` thresholds):** Filtering to users with `>= 200` ratings and books with `>= 100` ratings leaves `667` books and `888` active readers. Rare or newly published books cannot be queried or recommended via collaborative filtering.
- **Popularity bias:** Popular bestsellers appear disproportionately in co-read neighborhoods (`PopBias = 0.317` for `hybrid` vs. `0.179` for `adjusted_cosine`).
- **Dataset age & skew:** Book-Crossings was collected in 2004 and skews toward English-language fiction and high-volume raters; ~63% of interactions are implicit (`0`).
- **Streamlit Community Cloud free tier:**
  - Apps sleep after inactivity, causing a brief cold start on the first visit.
  - Measured local Python heap peak (`tracemalloc`) is **`67.19 MB`** with **`262.1 KB`** of precomputed artifacts and no `pandas` dependency at runtime.
  - **If the app hits resource limits:** lower `n_components` in `scripts/build_artifacts.py` (e.g., `50` → `30`), raise `min_book_ratings` to shrink the catalog, or instantiate only the selected model on demand instead of caching all five.

---

## Roadmap

- Add interactive explanations showing which shared readers or title/author tokens drove each recommendation.
- Support cold-start queries for unseen books using title/author TF-IDF fallback.
- Add `st.query_params` sharing so users can bookmark or share recommendation links.

---

## Lessons Learned

1. **Why the `200/100` thresholds mattered:** Using looser thresholds (`50` user ratings / `20` book ratings) produced sparser, noisier book vectors where just a few coincidental co-reads inflated cosine similarity—causing `"Where the Heart Is"` to return `"The Lovely Bones"` (`0.79`) and `"Blue Diary"` (`0.80`) instead of the expected neighbors.
2. **How we verified the fix:** After switching to `>= 200` user ratings and `>= 100` book ratings on raw `df_ratings` and verifying the neighbor order against `test_book_recommendation()`, `"Where the Heart Is"` returned `["I'll Be Seeing You" (0.8016), "The Weight of Water" (0.7709), "The Surgeon" (0.7699), "I Know This Much Is True" (0.7677), "The Lovely Bones: A Novel" (0.7235)]` and printed `You passed the challenge!`.
