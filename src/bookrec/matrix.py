"""Sparse book-user rating matrix construction, user-centering, and disk caching."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, load_npz, save_npz

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class BookUserMatrix:
    """Container for the sparse book-by-user matrix and index mappings."""

    matrix: csr_matrix
    titles: list[str]
    title_to_idx: dict[str, int]
    users: np.ndarray
    authors: list[str] | None = None
    isbns: list[str] | None = None


def build_book_user_matrix(df: pd.DataFrame) -> BookUserMatrix:
    """Build a CSR sparse matrix (books x users) directly from categorical codes.

    Avoids ``pandas.DataFrame.pivot_table``, which allocates a dense intermediate
    DataFrame before sparsification.
    """
    import pandas as pd

    deduped = df.drop_duplicates(subset=["title", "user"])

    title_cat = pd.Categorical(deduped["title"])
    user_cat = pd.Categorical(deduped["user"])

    row_idx = title_cat.codes
    col_idx = user_cat.codes
    ratings = deduped["rating"].to_numpy(dtype=np.float32)

    matrix = csr_matrix(
        (ratings, (row_idx, col_idx)),
        shape=(len(title_cat.categories), len(user_cat.categories)),
        dtype=np.float32,
    )

    titles = list(title_cat.categories)
    title_to_idx = {title: idx for idx, title in enumerate(titles)}
    users = user_cat.categories.to_numpy()

    authors: list[str] | None = None
    isbns: list[str] | None = None
    if "author" in deduped.columns or "isbn" in deduped.columns:
        unique_books = deduped.drop_duplicates(subset=["title"]).set_index("title")
        if "author" in unique_books.columns:
            author_map = unique_books["author"].fillna("").to_dict()
            authors = [str(author_map.get(t, "")) for t in titles]
        if "isbn" in unique_books.columns:
            isbn_map = unique_books["isbn"].fillna("").to_dict()
            isbns = [str(isbn_map.get(t, "")) for t in titles]

    return BookUserMatrix(
        matrix=matrix,
        titles=titles,
        title_to_idx=title_to_idx,
        users=users,
        authors=authors,
        isbns=isbns,
    )


def center_by_user(matrix: csr_matrix) -> csr_matrix:
    """Mean-center each user's non-zero ratings for adjusted cosine similarity.

    Operates directly on the sparse CSC column slices so unrated entries remain
    implicitly zero and no dense matrix is ever allocated.
    """
    csc = csc_matrix(matrix, copy=True, dtype=np.float32)
    for col in range(csc.shape[1]):
        start, end = csc.indptr[col], csc.indptr[col + 1]
        if end > start:
            col_data = csc.data[start:end]
            col_data -= col_data.mean()
    return csc.tocsr()


def save_matrix_bundle(bundle: BookUserMatrix, cache_dir: Path) -> None:
    """Persist sparse matrix and metadata to ``cache_dir`` using ``save_npz``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    save_npz(cache_dir / "matrix.npz", bundle.matrix)
    meta: dict[str, object] = {
        "titles": bundle.titles,
        "users": bundle.users.tolist(),
    }
    if bundle.authors is not None:
        meta["authors"] = bundle.authors
    if bundle.isbns is not None:
        meta["isbns"] = bundle.isbns
    (cache_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")


def load_matrix_bundle(cache_dir: Path) -> BookUserMatrix:
    """Load a cached ``BookUserMatrix`` from ``cache_dir``."""
    matrix = load_npz(cache_dir / "matrix.npz").tocsr()
    meta = json.loads((cache_dir / "metadata.json").read_text(encoding="utf-8"))
    titles: list[str] = meta["titles"]
    title_to_idx = {title: idx for idx, title in enumerate(titles)}
    users = np.array(meta["users"])
    authors: list[str] | None = meta.get("authors")
    isbns: list[str] | None = meta.get("isbns")
    return BookUserMatrix(
        matrix=matrix,
        titles=titles,
        title_to_idx=title_to_idx,
        users=users,
        authors=authors,
        isbns=isbns,
    )
