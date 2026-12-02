"""Stage 4 offline leave-one-out evaluation across all 5 models."""

from __future__ import annotations

import time

from bookrec.data import load_books, load_ratings, prepare_ratings
from bookrec.eval import evaluate_model
from bookrec.matrix import build_book_user_matrix
from bookrec.model import (
    AdjustedCosineRecommender,
    BaseRecommender,
    HybridRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
    SVDKNNRecommender,
)


def main() -> None:
    seed = 42
    k = 10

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
        SVDKNNRecommender(n_components=50, random_state=seed),
        HybridRecommender(collab_weight=0.75),
    ]

    print(f"Running leave-one-out evaluation (k={k}, seed={seed})...")
    print(
        f"{'Model':<18} {'Users':>6} {'Hit@10':>8} {'Recall@10':>10} "
        f"{'NDCG@10':>9} {'Coverage':>10} {'PopBias':>9} {'Time(s)':>8}"
    )
    print("-" * 86)

    for model in models:
        t0 = time.perf_counter()
        res = evaluate_model(model, bundle, k=k, seed=seed)
        elapsed = time.perf_counter() - t0
        print(
            f"{res.model_name:<18} {res.n_users:>6} {res.hit_rate:>8.4f} "
            f"{res.recall:>10.4f} {res.ndcg:>9.4f} {res.coverage:>10.4f} "
            f"{res.popularity_bias:>9.4f} {elapsed:>8.2f}"
        )


if __name__ == "__main__":
    main()
