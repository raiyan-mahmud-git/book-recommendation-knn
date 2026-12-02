"""Data loading, rating semantics, edition merging, and filtering for Book-Crossings."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
RatingMode = Literal["raw", "explicit_only", "weighted_implicit"]

_EDITION_SUFFIX_RE = re.compile(
    r"\s*\((?:paperback|hardcover|mass market paperback|audio cd|audiobook|reprint|edition|"
    r"oprah's book club[^)]*)\)\s*$",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


def load_books(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load BX-Books.csv with ISBN, title, and author columns."""
    books_path = data_dir / "BX-Books.csv"
    return pd.read_csv(
        books_path,
        encoding="ISO-8859-1",
        sep=";",
        header=0,
        names=["isbn", "title", "author"],
        usecols=["isbn", "title", "author"],
        dtype={"isbn": "str", "title": "str", "author": "str"},
    )


def load_ratings(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load BX-Book-Ratings.csv with user, ISBN, and rating columns."""
    ratings_path = data_dir / "BX-Book-Ratings.csv"
    return pd.read_csv(
        ratings_path,
        encoding="ISO-8859-1",
        sep=";",
        header=0,
        names=["user", "isbn", "rating"],
        usecols=["user", "isbn", "rating"],
        dtype={"user": "int32", "isbn": "str", "rating": "float32"},
    )


def canonical_title_key(title: str, author: str = "") -> str:
    """Create a normalized key so different editions of the same work group together."""
    clean_title = title.strip()
    # Iteratively strip trailing edition tags such as "(Paperback)" or "(Oprah's Book Club ...)"
    while True:
        stripped = _EDITION_SUFFIX_RE.sub("", clean_title).strip()
        if stripped == clean_title:
            break
        clean_title = stripped

    clean_title = _WHITESPACE_RE.sub(" ", clean_title).casefold()
    clean_author = _WHITESPACE_RE.sub(" ", (author or "").strip()).casefold()
    return f"{clean_title}::{clean_author}"


def merge_book_editions(df: pd.DataFrame) -> pd.DataFrame:
    """Map multiple ISBNs/edition titles of the same work to one canonical title.

    Chooses the most frequently rated original title in each ``(title_key, author)``
    group as the display title, then aggregates duplicate ``(title, user)`` ratings
    by taking the mean explicit/weighted rating.
    """
    work = df.copy()
    work["author"] = work["author"].fillna("")
    work["_canon_key"] = [
        canonical_title_key(t, a) for t, a in zip(work["title"], work["author"])
    ]

    # Pick the most common raw title per canonical work so display names stay natural
    title_freq = (
        work.groupby(["_canon_key", "title"], sort=False)
        .size()
        .reset_index(name="n")
        .sort_values(["_canon_key", "n", "title"], ascending=[True, False, True])
    )
    canon_to_display = title_freq.drop_duplicates("_canon_key").set_index("_canon_key")["title"]
    work["title"] = work["_canon_key"].map(canon_to_display)

    # Aggregate multiple editions rated by the same user intentionally
    aggregated = (
        work.groupby(["user", "title"], as_index=False, sort=False)
        .agg(rating=("rating", "mean"), author=("author", "first"), isbn=("isbn", "first"))
    )
    aggregated["rating"] = aggregated["rating"].astype("float32")
    return aggregated


def prepare_ratings(
    df_books: pd.DataFrame,
    df_ratings: pd.DataFrame,
    min_user_ratings: int = 200,
    min_book_ratings: int = 100,
    rating_mode: RatingMode = "raw",
    implicit_weight: float = 2.0,
    merge_editions: bool = False,
) -> pd.DataFrame:
    """Apply rating semantics, filter low-activity users/books, and optionally merge editions.

    Args:
        rating_mode:
            - ``"raw"``: Stage 1 baseline (keeps 0s as-is, filters on raw counts).
            - ``"explicit_only"``: Drops implicit 0 ratings before filtering.
            - ``"weighted_implicit"``: Maps implicit 0 ratings to ``implicit_weight``.
        implicit_weight: Positive weight assigned to implicit (0) ratings when
            ``rating_mode="weighted_implicit"``.
        merge_editions: If True, groups edition variants of the same work and averages
            duplicate ``(user, title)`` ratings deliberately.
    """
    ratings = df_ratings

    if rating_mode == "explicit_only":
        ratings = ratings[ratings["rating"] > 0]
    elif rating_mode == "weighted_implicit":
        ratings = ratings.copy()
        ratings.loc[ratings["rating"] == 0, "rating"] = float(implicit_weight)
    elif rating_mode != "raw":
        raise ValueError(f"Unknown rating_mode: {rating_mode!r}")

    user_counts = ratings["user"].value_counts()
    book_counts = ratings["isbn"].value_counts()

    filtered = ratings[
        ratings["user"].isin(user_counts[user_counts >= min_user_ratings].index)
        & ratings["isbn"].isin(book_counts[book_counts >= min_book_ratings].index)
    ]

    merged = pd.merge(filtered, df_books, on="isbn")

    if merge_editions:
        merged = merge_book_editions(merged)

    return merged
