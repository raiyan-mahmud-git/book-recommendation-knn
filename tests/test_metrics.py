"""Hand-computed unit tests for offline evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from bookrec.eval import (
    catalog_coverage,
    hit_rate_at_k,
    mean_popularity_bias,
    ndcg_at_k,
    recall_at_k,
)


def test_hit_rate_and_recall_at_k() -> None:
    ranked = [10, 20, 30, 40, 50]
    assert hit_rate_at_k(ranked, target=30, k=3) == 1.0
    assert hit_rate_at_k(ranked, target=40, k=3) == 0.0

    assert recall_at_k(ranked, targets={20, 40}, k=3) == pytest.approx(0.5)
    assert recall_at_k(ranked, targets={20, 40}, k=4) == pytest.approx(1.0)
    assert recall_at_k(ranked, targets=set(), k=3) == 0.0


def test_ndcg_at_k_hand_computed() -> None:
    ranked = [10, 20, 30]
    # Rank 1 -> 1 / log2(2) = 1.0
    assert ndcg_at_k(ranked, target=10, k=3) == pytest.approx(1.0)
    # Rank 2 -> 1 / log2(3)
    assert ndcg_at_k(ranked, target=20, k=3) == pytest.approx(1.0 / np.log2(3))
    # Rank 3 -> 1 / log2(4) = 0.5
    assert ndcg_at_k(ranked, target=30, k=3) == pytest.approx(0.5)
    # Beyond k -> 0.0
    assert ndcg_at_k(ranked, target=30, k=2) == 0.0


def test_catalog_coverage_and_popularity_bias() -> None:
    all_recs = [[0, 1], [1, 2]]
    # Unique recommended items: {0, 1, 2} out of 6 -> 0.5
    assert catalog_coverage(all_recs, n_items=6) == pytest.approx(0.5)

    pop = np.array([0.2, 0.8, 0.5, 1.0], dtype=np.float32)
    # Mean over [0.2, 0.8, 0.8, 0.5] = 2.3 / 4 = 0.575
    assert mean_popularity_bias(all_recs, pop) == pytest.approx(0.575)
