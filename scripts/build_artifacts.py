"""Preprocess Book-Crossings once and save lightweight artifacts to app/artifacts/."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bookrec.data import DEFAULT_DATA_DIR, load_books, load_ratings, prepare_ratings
from bookrec.matrix import build_book_user_matrix, save_matrix_bundle
from bookrec.model import SVDKNNRecommender

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "app" / "artifacts"


def build_artifacts(
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    n_components: int = 50,
    seed: int = 42,
) -> dict[str, int]:
    """Build and persist sparse matrix, metadata, and SVD embeddings."""
    df_books = load_books(data_dir)
    df_ratings = load_ratings(data_dir)
    df_merged = prepare_ratings(
        df_books,
        df_ratings,
        min_user_ratings=200,
        min_book_ratings=100,
        rating_mode="weighted_implicit",
        implicit_weight=2.0,
        merge_editions=True,
    )
    bundle = build_book_user_matrix(df_merged)
    save_matrix_bundle(bundle, artifacts_dir)

    svd = SVDKNNRecommender(n_components=n_components, random_state=seed)
    svd.fit(bundle)
    np.save(artifacts_dir / "svd_embeddings.npy", svd.embeddings_)

    sizes: dict[str, int] = {}
    for path in sorted(artifacts_dir.iterdir()):
        if path.is_file():
            sizes[path.name] = path.stat().st_size
    return sizes


def main() -> None:
    sizes = build_artifacts()
    total = sum(sizes.values())
    print(f"Saved artifacts to {DEFAULT_ARTIFACTS_DIR}:")
    for name, size in sizes.items():
        print(f"  - {name}: {size / 1024:.1f} KB ({size} bytes)")
    print(f"Total artifact size: {total / 1024:.1f} KB ({total / (1024 * 1024):.3f} MB)")


if __name__ == "__main__":
    main()
