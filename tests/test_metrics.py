import numpy as np
import pytest

from rag.metrics.retrieval import (
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

RANKED = ["a", "b", "c", "d"]
GOLD = {"b", "d", "z"}


def test_recall_at_k():
    assert recall_at_k(RANKED, GOLD, 2) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, GOLD, 4) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, set(), 2) == 0.0


def test_precision_at_k():
    assert precision_at_k(RANKED, GOLD, 2) == 0.5
    assert precision_at_k(RANKED, GOLD, 4) == 0.5
    assert precision_at_k(RANKED, GOLD, 1) == 0.0


def test_hit_rate_at_k():
    assert hit_rate_at_k(RANKED, GOLD, 1) == 0.0
    assert hit_rate_at_k(RANKED, GOLD, 2) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, GOLD) == 0.5
    assert reciprocal_rank(RANKED, {"x"}) == 0.0


def test_ndcg_at_k():
    dcg = 1 / np.log2(3) + 1 / np.log2(5)
    idcg = 1 + 1 / np.log2(3) + 1 / np.log2(4)
    assert ndcg_at_k(RANKED, GOLD, 4) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["b", "d"], {"b", "d"}, 2) == pytest.approx(1.0)
    assert ndcg_at_k(RANKED, set(), 2) == 0.0


@pytest.mark.parametrize(
    "metric", [recall_at_k, precision_at_k, hit_rate_at_k, ndcg_at_k]
)
def test_rejects_bad_k_and_duplicates(metric):
    with pytest.raises(ValueError):
        metric(RANKED, GOLD, 0)
    with pytest.raises(ValueError):
        metric(["a", "a"], GOLD, 1)


def test_reciprocal_rank_rejects_duplicates():
    with pytest.raises(ValueError):
        reciprocal_rank(["a", "a"], GOLD)
