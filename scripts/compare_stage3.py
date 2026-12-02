"""Stage 3 comparison: Popularity, Item-KNN, Adjusted Cosine, SVD+KNN, and Hybrid."""

from __future__ import annotations

import time

from bookrec.data import load_books, load_ratings, prepare_ratings
from bookrec.matrix import build_book_user_matrix
from bookrec.model import (
    AdjustedCosineRecommender,
    BaseRecommender,
    HybridRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
    SVDKNNRecommender,
)

SAMPLE_BOOKS = [
    "Where the Heart Is (Oprah's Book Club (Paperback))",
    "The Da Vinci Code",
    "Harry Potter and the Chamber of Secrets (Book 2)",
]


def main() -> None:
    df_books = load_books()
    df_ratings = load_ratings()
    df_merged = prepare_ratings(
        df_books,
        df_ratings,
        rating_mode="weighted_implicit",
        implicit_weight=2.0,
        merge_editions=True,
    )
    bundle = build_book_user_matrix(df_merged)

    models: list[BaseRecommender] = [
        PopularityRecommender(),
        ItemKNNRecommender(),
        AdjustedCosineRecommender(),
        SVDKNNRecommender(n_components=50, random_state=42),
        HybridRecommender(collab_weight=0.75),
    ]

    for model in models:
        t0 = time.perf_counter()
        model.fit(bundle)
        elapsed = time.perf_counter() - t0
        print(f"Fitted {model.name:16s} in {elapsed:.4f}s")

    for book in SAMPLE_BOOKS:
        print(f"\n=== {book} ===")
        for model in models:
            recs = model.similar_items(book, k=5)
            formatted = ", ".join(f"{title} ({score:.3f})" for title, score in recs)
            print(f"  {model.name:16s}: {formatted}")

    hybrid = models[-1]
    assert isinstance(hybrid, HybridRecommender)
    print("\n=== Hybrid weight tuning for 'The Da Vinci Code' ===")
    for w in (1.0, 0.75, 0.4):
        recs = hybrid.similar_items("The Da Vinci Code", k=5, collab_weight=w)
        formatted = ", ".join(f"{title} ({score:.3f})" for title, score in recs)
        print(f"  collab_weight={w:<4}: {formatted}")


if __name__ == "__main__":
    main()
