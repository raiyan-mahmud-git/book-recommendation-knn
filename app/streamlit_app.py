"""Streamlit web app for the Book Recommendation Engine."""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from sklearn.neighbors import NearestNeighbors

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bookrec.matrix import BookUserMatrix, load_matrix_bundle
from bookrec.model import (
    AdjustedCosineRecommender,
    BaseRecommender,
    BookNotFoundError,
    HybridRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
    SVDKNNRecommender,
)

ARTIFACTS_DIR = Path(
    os.environ.get("BOOKREC_ARTIFACTS_DIR", str(Path(__file__).resolve().parent / "artifacts"))
)

_FALLBACK_COVER_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='120' height='180' viewBox='0 0 120 180'>"
    "<rect width='120' height='180' rx='6' fill='%23e2e8f0'/>"
    "<text x='60' y='88' text-anchor='middle' font-family='sans-serif' "
    "font-size='12' fill='%23475569'>No Cover</text></svg>"
)

MODEL_LABELS = {
    "Hybrid (Collab + Content)": "hybrid",
    "Item-Item KNN (Cosine)": "knn",
    "SVD Embeddings + KNN": "svd",
    "Adjusted Cosine (User-Centered)": "adjusted",
    "Popularity Baseline": "popularity",
}


@st.cache_resource(show_spinner="Loading book catalog and models...")
def load_engine() -> tuple[BookUserMatrix, dict[str, BaseRecommender]]:
    """Load precomputed artifacts once and fit lightweight recommenders."""
    bundle = load_matrix_bundle(ARTIFACTS_DIR)

    svd_model = SVDKNNRecommender(n_components=50, random_state=42)
    svd_emb_path = ARTIFACTS_DIR / "svd_embeddings.npy"
    if svd_emb_path.exists():
        svd_model.titles = bundle.titles
        svd_model.title_to_idx = bundle.title_to_idx
        svd_model.authors = bundle.authors or [""] * len(bundle.titles)
        svd_model.matrix_ = bundle.matrix
        svd_model.embeddings_ = np.load(svd_emb_path).astype(np.float32)
        svd_model.nn_ = NearestNeighbors(metric="cosine", algorithm="brute")
        svd_model.nn_.fit(svd_model.embeddings_)
    else:
        svd_model.fit(bundle)

    models: dict[str, BaseRecommender] = {
        "hybrid": HybridRecommender(collab_weight=0.75).fit(bundle),
        "knn": ItemKNNRecommender().fit(bundle),
        "svd": svd_model,
        "adjusted": AdjustedCosineRecommender().fit(bundle),
        "popularity": PopularityRecommender().fit(bundle),
    }
    return bundle, models


def _build_explanation(
    rec_idx: int,
    query_indices: list[int],
    bundle: BookUserMatrix,
    model_key: str,
) -> str:
    authors = bundle.authors or [""] * len(bundle.titles)
    rec_author = authors[rec_idx].strip().casefold()
    query_authors = {authors[i].strip().casefold() for i in query_indices if authors[i].strip()}

    if model_key == "popularity":
        n_ratings = int(bundle.matrix[rec_idx].nnz)
        return f"Popular across {n_ratings} active readers in the catalog."

    if rec_author and rec_author in query_authors:
        return f"By the same author ({authors[rec_idx]}) with strong reader overlap."

    if len(query_indices) == 1:
        anchor = bundle.titles[query_indices[0]]
        short_anchor = anchor if len(anchor) <= 42 else f"{anchor[:39]}..."
        return f"Liked by readers who also liked {short_anchor}."

    return f"Matches your {len(query_indices)}-book reading profile."


def _cover_html(isbn: str, title: str) -> str:
    safe_title = html.escape(title)
    if not isbn:
        src = _FALLBACK_COVER_SVG
    else:
        src = f"https://covers.openlibrary.org/b/isbn/{html.escape(isbn)}-M.jpg?default=false"
    return (
        f'<img src="{src}" alt="{safe_title}" loading="lazy" '
        f'onerror="this.onerror=null;this.src=\'{_FALLBACK_COVER_SVG}\';" '
        'style="width:96px;height:144px;object-fit:cover;border-radius:6px;margin-bottom:8px;" />'
    )


def _apply_theme(dark_mode: bool) -> None:
    """Apply the selected app palette while leaving Streamlit's controls native."""
    if dark_mode:
        background = "#0e1117"
        surface = "#1b2230"
        text = "#f1f5f9"
        muted = "#a8b3c2"
        border = "#344154"
    else:
        background = "#ffffff"
        surface = "#f8fafc"
        text = "#172033"
        muted = "#526176"
        border = "#dbe3ed"

    st.markdown(
        f"""
        <style>
        :root {{
            color-scheme: {"dark" if dark_mode else "light"};
            --bookrec-bg: {background};
            --bookrec-surface: {surface};
            --bookrec-text: {text};
            --bookrec-muted: {muted};
            --bookrec-border: {border};
        }}
        .stApp, [data-testid="stHeader"] {{ background: var(--bookrec-bg); }}
        [data-testid="stSidebar"] > div {{ background: var(--bookrec-surface); }}
        [data-testid="stAppViewContainer"] {{ background: var(--bookrec-bg); }}
        [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li, [data-testid="stWidgetLabel"] p,
        [data-testid="stCaptionContainer"], [data-testid="stTitle"],
        [data-testid="stSubheader"], [data-testid="stHeader"] {{ color: var(--bookrec-text); }}
        [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li {{ font-size: 1.35rem; line-height: 1.6; }}
        [data-testid="stCaptionContainer"] {{ color: var(--bookrec-muted); font-size: 1.25rem; }}
        [data-testid="stWidgetLabel"] p {{ font-size: 1.3rem; }}
        [data-testid="stTitle"] h1 {{ font-size: 3.2rem; }}
        [data-testid="stSubheader"] h2 {{ font-size: 2.15rem; }}
        [data-testid="stTextInput"] input, [data-testid="stSelectbox"] div[role="combobox"],
        [data-testid="stMultiSelect"] div[role="combobox"] {{ font-size: 1.3rem; }}
        [data-testid="stMetricValue"] {{ font-size: 2rem; }}
        [data-testid="stProgress"] p {{ font-size: 1.1rem; }}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {{
            font-size: 1rem;
            line-height: 1.45;
        }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ font-size: 0.9rem; }}
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{ font-size: 1rem; }}
        [data-testid="stSidebar"] [data-testid="stSelectbox"] div[role="combobox"],
        [data-testid="stSidebar"] [data-testid="stMultiSelect"] div[role="combobox"] {{
            font-size: 1rem;
        }}
        [data-testid="stSidebar"] [data-testid="stMetricValue"] {{ font-size: 1.5rem; }}
        [data-testid="stSidebar"] [data-testid="stMetricLabel"] {{ font-size: 0.9rem; }}
        [data-testid="stSidebar"] [data-testid="stHeader"] h1,
        [data-testid="stSidebar"] [data-testid="stHeader"] h2 {{ font-size: 1.5rem; }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background: var(--bookrec-surface);
            border-color: var(--bookrec-border);
        }}
        [data-testid="stTextInput"] input, [data-testid="stSelectbox"] div[role="combobox"],
        [data-testid="stMultiSelect"] div[role="combobox"] {{
            background: var(--bookrec-surface);
            color: var(--bookrec-text);
            border-color: var(--bookrec-border);
        }}
        [data-testid="stExpander"] {{ border-color: var(--bookrec-border); }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Book Recommendation Engine",
        page_icon="📚",
        layout="wide",
    )

    st.title("Book Recommendation Engine")
    st.caption(
        "Collaborative filtering, SVD embeddings, and hybrid content recommendations "
        "on the Book-Crossings dataset."
    )

    if not (ARTIFACTS_DIR / "matrix.npz").exists():
        st.error(
            "Precomputed artifacts not found in `app/artifacts/`. "
            "Run `python scripts/build_artifacts.py` first."
        )
        return

    bundle, models = load_engine()

    with st.sidebar:
        st.header("Settings")
        dark_mode = st.toggle("Dark mode", value=False, key="dark_mode")
        model_label = st.selectbox("Model", list(MODEL_LABELS.keys()), index=0)
        model_key = MODEL_LABELS[model_label]

        top_k = st.slider("Number of recommendations", min_value=3, max_value=12, value=6)

        collab_weight = 0.75
        if model_key == "hybrid":
            collab_weight = st.slider(
                "Collaborative vs. Content weight",
                min_value=0.0,
                max_value=1.0,
                value=0.75,
                step=0.05,
                help="1.0 = pure reader overlap; 0.0 = pure author + title similarity.",
            )

        show_covers = st.checkbox("Show book covers (Open Library)", value=True)

        st.divider()
        st.metric("Catalog books", f"{bundle.matrix.shape[0]:,}")
        st.metric("Active readers", f"{bundle.matrix.shape[1]:,}")

    _apply_theme(dark_mode)

    mode = st.radio(
        "Query mode",
        ["Single book", "Books I liked (multi-book profile)"],
        horizontal=True,
    )

    selected_books: list[str] = []
    if mode == "Single book":
        choice = st.selectbox(
            "Choose or type a book title",
            options=bundle.titles,
            index=None,
            placeholder="Start typing a title (e.g., Where the Heart Is, The Da Vinci Code)...",
        )
        if choice:
            selected_books = [choice]
    else:
        selected_books = st.multiselect(
            "Select 2 or more books you liked",
            options=bundle.titles,
            placeholder="Pick books to average into your taste profile...",
        )

    if not selected_books:
        st.info("Select at least one book above to generate personalized recommendations.")
    else:
        try:
            model = models[model_key]
            if isinstance(model, HybridRecommender):
                recs = model.similar_to_profile(
                    selected_books, k=top_k, collab_weight=collab_weight
                )
            else:
                recs = model.similar_to_profile(selected_books, k=top_k)
        except BookNotFoundError as exc:
            st.warning(str(exc))
            recs = []

        if recs:
            query_indices = [bundle.title_to_idx[t] for t in selected_books]
            authors = bundle.authors or [""] * len(bundle.titles)
            isbns = bundle.isbns or [""] * len(bundle.titles)

            st.subheader(f"Top {len(recs)} recommendations ({model_label})")
            cols_per_row = 3
            for row_start in range(0, len(recs), cols_per_row):
                cols = st.columns(cols_per_row)
                for offset, (title, score) in enumerate(recs[row_start : row_start + cols_per_row]):
                    rec_idx = bundle.title_to_idx[title]
                    author = authors[rec_idx] or "Unknown author"
                    isbn = isbns[rec_idx]
                    clamped_score = max(0.0, min(1.0, float(score)))
                    explanation = _build_explanation(rec_idx, query_indices, bundle, model_key)

                    with cols[offset]:
                        with st.container(border=True):
                            if show_covers:
                                st.markdown(_cover_html(isbn, title), unsafe_allow_html=True)
                            st.markdown(f"**{title}**")
                            st.caption(f"by {author}")
                            st.progress(clamped_score, text=f"Similarity: {clamped_score:.0%}")
                            st.caption(explanation)

    with st.expander("How it works"):
        st.markdown(
            """
            1. **Sparse Book-User Matrix:** Book-Crossings ratings are filtered to active readers
               (>= 200 ratings) and well-rated books (>= 100 ratings), with edition variants merged
               and implicit `0` reads weighted at `2.0`.
            2. **Models:** Compare pure collaborative filtering (`Item-Item KNN`), user-centered
               `Adjusted Cosine`, 50-dimensional `TruncatedSVD` embeddings, a `Popularity` baseline,
               and a `Hybrid` model blending reader overlap with author + title TF-IDF similarity.
            3. **Multi-Book Profiles:** Selecting multiple liked books L2-normalizes and averages
               their vectors to find books near your combined taste.
            """
        )

    st.divider()
    st.caption(
        "Book covers are loaded client-side from the "
        "[Open Library Covers API](https://openlibrary.org/dev/docs/api/covers)."
    )


if __name__ == "__main__":
    main()
