import numpy as np

def recall_at_k(ranked: list, gold_set: set, k: int) -> float:
    if k <= 0 or len(ranked) != len(set(ranked)):
        raise ValueError("require positive k and unique document IDs")
    if not gold_set:
        return 0.0
    hit = sum(1 for d in ranked[:k] if d in gold_set)
    return hit / len(gold_set)



def reciprocal_rank(ranked: list, gold_set: set) -> float:
    if len(ranked) != len(set(ranked)):
        raise ValueError("require unique document IDs")
    for rank, d in enumerate(ranked, start=1):
        if d in gold_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list, gold_set: set, k: int) -> float:
    if k <= 0 or len(ranked) != len(set(ranked)):
        raise ValueError("require positive k and unique document IDs")
    gains = [1.0 if d in gold_set else 0.0 for d in ranked[:k]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    n_gold_in_topk = min(k, len(gold_set))
    idcg = sum(1.0 / np.log2(i + 2) for i in range(n_gold_in_topk))
    return dcg / idcg if idcg else 0.0


def precision_at_k(ranked: list, gold_set: set, k: int) -> float:
    if k <= 0 or len(ranked) != len(set(ranked)):
        raise ValueError("require positive k and unique document IDs")
    return sum(1 for d in ranked[:k] if d in gold_set) / k


def hit_rate_at_k(ranked: list, gold_set: set, k: int) -> float:
    if k <= 0 or len(ranked) != len(set(ranked)):
        raise ValueError("require positive k and unique document IDs")
    return 1.0 if any(d in gold_set for d in ranked[:k]) else 0.0