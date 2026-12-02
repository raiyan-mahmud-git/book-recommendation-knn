"""Recommendation query logic and freeCodeCamp compatibility wrapper."""

from __future__ import annotations

import difflib
from pathlib import Path

from sklearn.neighbors import NearestNeighbors

from bookrec.data import DEFAULT_DATA_DIR, load_books, load_ratings, prepare_ratings
from bookrec.matrix import BookUserMatrix, build_book_user_matrix
from bookrec.model import BookNotFoundError, fit_knn


def recommend_books(
    book: str,
    bundle: BookUserMatrix,
    model: NearestNeighbors,
    n: int = 5,
    reverse_order: bool = True,
) -> list[list[object]]:
    """Return top-``n`` similar books as ``[[title, cosine_distance], ...]``.

    Excludes the queried book by its row index rather than assuming it sits
    at neighbor position 0.
    """
    if book not in bundle.title_to_idx:
        suggestions = difflib.get_close_matches(book, bundle.titles, n=3, cutoff=0.5)
        raise BookNotFoundError(book, suggestions=suggestions)

    query_idx = bundle.title_to_idx[book]
    query_vec = bundle.matrix[query_idx]

    n_query = min(n + 1, len(bundle.titles))
    distances, indices = model.kneighbors(query_vec, n_neighbors=n_query)

    results: list[list[object]] = []
    for dist, idx in zip(distances[0], indices[0]):
        if int(idx) == query_idx:
            continue
        results.append([bundle.titles[int(idx)], float(dist)])
        if len(results) == n:
            break

    if reverse_order:
        results.reverse()

    return results


_CACHED_PIPELINE: tuple[BookUserMatrix, NearestNeighbors] | None = None


def _get_default_pipeline(
    data_dir: Path = DEFAULT_DATA_DIR,
) -> tuple[BookUserMatrix, NearestNeighbors]:
    global _CACHED_PIPELINE
    if _CACHED_PIPELINE is None:
        df_books = load_books(data_dir)
        df_ratings = load_ratings(data_dir)
        df_merged = prepare_ratings(
            df_books, df_ratings, min_user_ratings=200, min_book_ratings=100
        )
        bundle = build_book_user_matrix(df_merged)
        model = fit_knn(bundle.matrix)
        _CACHED_PIPELINE = (bundle, model)
    return _CACHED_PIPELINE


def get_recommends(book: str = "") -> list[object]:
    """Thin freeCodeCamp-compatible wrapper returning ``[book, [[title, dist], ...]]``."""
    bundle, model = _get_default_pipeline()
    recs = recommend_books(book=book, bundle=bundle, model=model, n=5, reverse_order=True)
    return [book, recs]
