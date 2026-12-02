"""Regression test for the freeCodeCamp Book Recommendation KNN baseline."""

from __future__ import annotations

import pytest

from bookrec.data import DEFAULT_DATA_DIR
from bookrec.recommend import get_recommends

HAS_RAW_DATA = (
    (DEFAULT_DATA_DIR / "BX-Books.csv").exists()
    and (DEFAULT_DATA_DIR / "BX-Book-Ratings.csv").exists()
)


@pytest.mark.skipif(not HAS_RAW_DATA, reason="Raw Book-Crossings CSVs not present in data/")
def test_book_recommendation() -> None:
    recommends = get_recommends("Where the Heart Is (Oprah's Book Club (Paperback))")

    assert recommends[0] == "Where the Heart Is (Oprah's Book Club (Paperback))"

    expected_books = [
        "I'll Be Seeing You",
        "The Weight of Water",
        "The Surgeon",
        "I Know This Much Is True",
    ]
    expected_dists = [0.8, 0.77, 0.77, 0.77]

    for i in range(2):
        assert recommends[1][i][0] in expected_books
        assert abs(recommends[1][i][1] - expected_dists[i]) < 0.05
