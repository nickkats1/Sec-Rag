from collections.abc import Hashable, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any

import numpy as np

def recall_at_k(
    retrieved_ids: Sequence[Hashable], relevant_ids: AbstractSet[Hashable], k: int
) -> float:
    top_k = set(retrieved_ids[:k])
    if not relevant_ids:
        return 0.0
    return len(top_k & relevant_ids) / len(relevant_ids)




def reciprocal_rank(
    retrieved: Sequence[Hashable], relevant: AbstractSet[Hashable]
) -> float:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0

def mean_reciprocal_rank(queries: list[dict]) -> float:
    rr_scores = [
        reciprocal_rank(q["retrieved"], q["relevant"])
        for q in queries
    ]
    return sum(rr_scores) / len(rr_scores)





def dcg_at_k(relevance_scores: list[float], k: int) -> float:
    scores = np.array(relevance_scores[:k])
    positions = np.arange(1, len(scores) + 1)
    return np.sum(scores / np.log2(positions + 1))


def ndcg_at_k(retrieved_relevance: list[float], k: int) -> float:
    actual_dcg = dcg_at_k(retrieved_relevance, k)
    ideal_order = sorted(retrieved_relevance, reverse=True)
    ideal_dcg = dcg_at_k(ideal_order, k)

    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg





def pages_from_docs(docs: list[Any]) -> list[tuple[str, int]]:
    return list(dict.fromkeys(
        (Path(doc.metadata["source"]).name, int(doc.metadata["page"])) for doc in docs
    ))
