"""Unit tests for recommenders, self-exclusion, error handling, and search."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from bookrec.matrix import BookUserMatrix
from bookrec.model import (
    AdjustedCosineRecommender,
    BookNotFoundError,
    HybridRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
    SVDKNNRecommender,
)
from bookrec.recommend import recommend_books
from bookrec.search import resolve_title, search_titles


@pytest.fixture
def tiny_bundle() -> BookUserMatrix:
    """5-book x 4-user fixture with two clear clusters and one identical-vector pair."""
    # Book A & Book A_clone have identical vectors [9, 8, 0, 0]
    # Book B is close to A: [8, 9, 0, 0]
    # Book C & Book D are in another cluster: [0, 0, 9, 8] and [0, 0, 8, 9]
    dense = np.array(
        [
            [9.0, 8.0, 0.0, 0.0],  # 0: Alpha One
            [9.0, 8.0, 0.0, 0.0],  # 1: Alpha Twin (identical to Alpha One)
            [8.0, 9.0, 0.0, 0.0],  # 2: Alpha Sequel
            [0.0, 0.0, 9.0, 8.0],  # 3: Beta Space
            [0.0, 0.0, 8.0, 9.0],  # 4: Gamma Stars
        ],
        dtype=np.float32,
    )
    titles = [
        "Alpha One",
        "Alpha Twin",
        "Alpha Sequel",
        "Beta Space",
        "Gamma Stars",
    ]
    authors = [
        "Alice Author",
        "Bob Author",
        "Alice Author",
        "Carol Writer",
        "Dave Writer",
    ]
    return BookUserMatrix(
        matrix=csr_matrix(dense),
        titles=titles,
        title_to_idx={t: i for i, t in enumerate(titles)},
        users=np.array([1, 2, 3, 4]),
        authors=authors,
    )


def test_self_exclusion_with_identical_vectors(tiny_bundle: BookUserMatrix) -> None:
    model = ItemKNNRecommender().fit(tiny_bundle)
    recs = model.similar_items("Alpha One", k=2)
    rec_titles = [title for title, _ in recs]

    assert "Alpha One" not in rec_titles
    assert rec_titles[0] == "Alpha Twin"
    assert recs[0][1] == pytest.approx(1.0, abs=1e-5)
    assert rec_titles[1] == "Alpha Sequel"


def test_recommend_books_wrapper_excludes_query_index(tiny_bundle: BookUserMatrix) -> None:
    knn = ItemKNNRecommender().fit(tiny_bundle)
    recs = recommend_books("Alpha One", tiny_bundle, knn.nn_, n=2, reverse_order=False)
    assert [t for t, _ in recs] == ["Alpha Twin", "Alpha Sequel"]


def test_book_not_found_raises_with_suggestions(tiny_bundle: BookUserMatrix) -> None:
    model = ItemKNNRecommender().fit(tiny_bundle)
    with pytest.raises(BookNotFoundError) as exc_info:
        model.similar_items("Alpha On", k=2)

    assert "Alpha One" in exc_info.value.suggestions


def test_all_models_fit_and_return_k(tiny_bundle: BookUserMatrix) -> None:
    models = [
        PopularityRecommender(),
        ItemKNNRecommender(),
        AdjustedCosineRecommender(),
        SVDKNNRecommender(n_components=3, random_state=42),
        HybridRecommender(collab_weight=0.75),
    ]
    for model in models:
        model.fit(tiny_bundle)
        recs = model.similar_items("Alpha One", k=3)
        assert len(recs) == 3
        assert all(title != "Alpha One" for title, _ in recs)


def test_multi_book_profile_excludes_inputs(tiny_bundle: BookUserMatrix) -> None:
    model = HybridRecommender(collab_weight=0.75).fit(tiny_bundle)
    recs = model.similar_to_profile(["Alpha One", "Beta Space"], k=2)
    rec_titles = [t for t, _ in recs]
    assert len(rec_titles) == 2
    assert "Alpha One" not in rec_titles
    assert "Beta Space" not in rec_titles


def test_fuzzy_search_and_resolve(tiny_bundle: BookUserMatrix) -> None:
    matches = search_titles("alpha seqel", tiny_bundle.titles, limit=2)
    assert matches[0][0] == "Alpha Sequel"
    assert resolve_title("beta space", tiny_bundle.titles) == "Beta Space"

    with pytest.raises(BookNotFoundError):
        resolve_title("zzzzzzzzzz", tiny_bundle.titles)
