"""Offline leave-one-out evaluation and ranking metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from bookrec.matrix import BookUserMatrix
from bookrec.model import BaseRecommender


@dataclass(frozen=True)
class EvalResult:
    """Aggregated offline evaluation metrics for one model."""

    model_name: str
    n_users: int
    k: int
    hit_rate: float
    recall: float
    ndcg: float
    coverage: float
    popularity_bias: float


def hit_rate_at_k(ranked_items: list[int], target: int, k: int) -> float:
    """Return 1.0 if ``target`` is in the top-``k`` items, else 0.0."""
    return 1.0 if target in ranked_items[:k] else 0.0


def recall_at_k(ranked_items: list[int], targets: set[int], k: int) -> float:
    """Return fraction of ``targets`` recovered in the top-``k`` items."""
    if not targets:
        return 0.0
    hits = sum(1 for item in ranked_items[:k] if item in targets)
    return hits / len(targets)


def ndcg_at_k(ranked_items: list[int], target: int, k: int) -> float:
    """Return NDCG@k for a single held-out relevant item."""
    for rank, item in enumerate(ranked_items[:k], start=1):
        if item == target:
            return float(1.0 / np.log2(rank + 1))
    return 0.0


def catalog_coverage(all_recommended: list[list[int]], n_items: int) -> float:
    """Share of catalog items ever recommended across all evaluated users."""
    if n_items <= 0:
        return 0.0
    unique = {item for recs in all_recommended for item in recs}
    return len(unique) / n_items


def mean_popularity_bias(
    all_recommended: list[list[int]],
    item_popularity: np.ndarray,
) -> float:
    """Average normalized popularity (0..1) of recommended items."""
    scores = [float(item_popularity[item]) for recs in all_recommended for item in recs]
    return float(np.mean(scores)) if scores else 0.0


def make_leave_one_out_split(
    matrix: csr_matrix,
    seed: int = 42,
    min_user_items: int = 2,
) -> tuple[csr_matrix, dict[int, int]]:
    """Hold out one rated item per eligible user, returning (train_matrix, held_out_map)."""
    rng = np.random.default_rng(seed)
    csc = csc_matrix(matrix, copy=True, dtype=np.float32)
    held_out: dict[int, int] = {}

    for user_idx in range(csc.shape[1]):
        start, end = csc.indptr[user_idx], csc.indptr[user_idx + 1]
        if end - start < min_user_items:
            continue
        pos = int(rng.integers(start, end))
        held_out[user_idx] = int(csc.indices[pos])
        csc.data[pos] = 0.0

    csc.eliminate_zeros()
    return csc.tocsr(), held_out


def evaluate_model(
    model: BaseRecommender,
    bundle: BookUserMatrix,
    k: int = 10,
    seed: int = 42,
    candidate_pool: int = 30,
    max_seed_items: int = 15,
) -> EvalResult:
    """Run leave-one-out evaluation for ``model`` on ``bundle``."""
    train_mat, held_out = make_leave_one_out_split(bundle.matrix, seed=seed)
    train_bundle = BookUserMatrix(
        matrix=train_mat,
        titles=bundle.titles,
        title_to_idx=bundle.title_to_idx,
        users=bundle.users,
        authors=bundle.authors,
    )
    model.fit(train_bundle)

    # Normalized popularity (0..1) from training interactions
    counts = np.diff(train_mat.indptr).astype(np.float32)
    max_c = float(counts.max()) if counts.size > 0 and counts.max() > 0 else 1.0
    norm_pop = counts / max_c

    train_csc = csc_matrix(train_mat)
    hits: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    all_recs: list[list[int]] = []

    for user_idx, target_idx in held_out.items():
        start, end = train_csc.indptr[user_idx], train_csc.indptr[user_idx + 1]
        user_items = train_csc.indices[start:end]
        user_ratings = train_csc.data[start:end]

        if len(user_items) == 0:
            continue

        # Use the user's highest-rated (up to max_seed_items) books as query seeds
        order = np.argsort(-user_ratings, kind="mergesort")[:max_seed_items]
        seen = set(int(i) for i in user_items)

        candidate_scores: dict[int, float] = {}
        for pos in order:
            seed_item = int(user_items[pos])
            seed_weight = float(user_ratings[pos])
            for rec_title, sim in model.similar_items(seed_item, k=candidate_pool):
                rec_idx = train_bundle.title_to_idx[rec_title]
                if rec_idx in seen:
                    continue
                candidate_scores[rec_idx] = candidate_scores.get(rec_idx, 0.0) + sim * seed_weight

        ranked = [
            idx
            for idx, _ in sorted(candidate_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        ]

        hits.append(hit_rate_at_k(ranked, target_idx, k))
        recalls.append(recall_at_k(ranked, {target_idx}, k))
        ndcgs.append(ndcg_at_k(ranked, target_idx, k))
        all_recs.append(ranked)

    return EvalResult(
        model_name=model.name,
        n_users=len(hits),
        k=k,
        hit_rate=float(np.mean(hits)) if hits else 0.0,
        recall=float(np.mean(recalls)) if recalls else 0.0,
        ndcg=float(np.mean(ndcgs)) if ndcgs else 0.0,
        coverage=catalog_coverage(all_recs, len(bundle.titles)),
        popularity_bias=mean_popularity_bias(all_recs, norm_pop),
    )
