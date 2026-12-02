"""Stage 2 comparison: explicit/implicit ratings, edition merging, adjusted cosine, and caching."""

from __future__ import annotations

import time

from bookrec.data import DEFAULT_DATA_DIR, load_books, load_ratings, prepare_ratings
from bookrec.matrix import (
    BookUserMatrix,
    build_book_user_matrix,
    center_by_user,
    load_matrix_bundle,
    save_matrix_bundle,
)
from bookrec.model import fit_knn
from bookrec.recommend import BookNotFoundError, recommend_books

CACHE_ROOT = DEFAULT_DATA_DIR / "cache" / "stage2_demo"

SAMPLE_BOOKS = [
    "Where the Heart Is (Oprah's Book Club (Paperback))",
    "The Lovely Bones: A Novel",
    "The Da Vinci Code",
    "Harry Potter and the Chamber of Secrets (Book 2)",
    "The Secret Life of Bees",
]


def main() -> None:
    t0 = time.perf_counter()
    df_books = load_books()
    df_ratings = load_ratings()
    load_time = time.perf_counter() - t0
    print(f"Loaded raw CSVs in {load_time:.2f}s")

    # 1. Stage 1 baseline (raw ratings, no edition merge)
    df_raw = prepare_ratings(df_books, df_ratings, rating_mode="raw", merge_editions=False)
    bundle_raw = build_book_user_matrix(df_raw)

    # 2. Explicit-only check (count how much data survives 200/100)
    df_exp = prepare_ratings(df_books, df_ratings, rating_mode="explicit_only", merge_editions=True)
    bundle_exp = build_book_user_matrix(df_exp)

    # 3. Weighted implicit (0 -> 2.0) + edition merge
    t1 = time.perf_counter()
    df_imp = prepare_ratings(
        df_books,
        df_ratings,
        rating_mode="weighted_implicit",
        implicit_weight=2.0,
        merge_editions=True,
    )
    bundle_imp = build_book_user_matrix(df_imp)
    cold_time = time.perf_counter() - t1

    # Save and reload from disk cache
    save_matrix_bundle(bundle_imp, CACHE_ROOT)
    t2 = time.perf_counter()
    bundle_imp_cached = load_matrix_bundle(CACHE_ROOT)
    cache_time = time.perf_counter() - t2

    # 4. Adjusted cosine (user-centered) on weighted_implicit + edition merge
    centered_mat = center_by_user(bundle_imp_cached.matrix)
    bundle_adj = BookUserMatrix(
        matrix=centered_mat,
        titles=bundle_imp_cached.titles,
        title_to_idx=bundle_imp_cached.title_to_idx,
        users=bundle_imp_cached.users,
    )

    print("\n=== Matrix Shapes & Caching ===")
    print(f"Raw baseline (0=unrated, no merge):  {bundle_raw.matrix.shape}, nnz={bundle_raw.matrix.nnz}")  # noqa: E501
    print(f"Explicit-only (200/100, merged):     {bundle_exp.matrix.shape}, nnz={bundle_exp.matrix.nnz}")  # noqa: E501
    print(f"Weighted implicit (0->2.0, merged):  {bundle_imp.matrix.shape}, nnz={bundle_imp.matrix.nnz}")  # noqa: E501
    print(f"Cold build time: {cold_time:.2f}s | Disk cache load time: {cache_time:.4f}s")

    knn_raw = fit_knn(bundle_raw.matrix)
    knn_imp = fit_knn(bundle_imp_cached.matrix)
    knn_adj = fit_knn(bundle_adj.matrix)

    print("\n=== 5-Book Before / After Comparison (closest-first, top 5) ===")
    for book in SAMPLE_BOOKS:
        print(f"\nBook: {book}")
        for label, bnd, mdl in [
            ("Baseline (raw, no merge)", bundle_raw, knn_raw),
            ("Weighted implicit + merge", bundle_imp_cached, knn_imp),
            ("Adjusted cosine + merge", bundle_adj, knn_adj),
        ]:
            try:
                recs = recommend_books(book, bnd, mdl, n=5, reverse_order=False)
                formatted = ", ".join(f"{t} ({d:.3f})" for t, d in recs)
            except BookNotFoundError as exc:
                formatted = str(exc)
            print(f"  {label:28s}: {formatted}")


if __name__ == "__main__":
    main()
