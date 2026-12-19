import numpy as np

def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Compute Recall@k.

    Args:
        retrieved: Ordered list of retrieved document IDs.
        relevant: Set of ground-truth relevant document IDs.
        k: Number of top results to consider.
    """
    if not relevant:
        return 0.0
    top_k = set(retrieved[:k])
    return len(top_k & relevant) / len(relevant)



def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """Compute reciprocal rank for a single query."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0

def mean_reciprocal_rank(queries: list[dict]) -> float:
    """Compute MRR across multiple queries.

    Each query dict has 'retrieved' (list) and 'relevant' (set).
    """
    rr_scores = [
        reciprocal_rank(q["retrieved"], q["relevant"])
        for q in queries
    ]
    return sum(rr_scores) / len(rr_scores)



def dcg_at_k(relevance_scores: list[float], k: int) -> float:
    """Compute DCG@k."""
    scores = np.array(relevance_scores[:k])
    positions = np.arange(1, len(scores) + 1)
    return np.sum(scores / np.log2(positions + 1))

def ndcg_at_k(retrieved_relevance: list[float], k: int) -> float:
    """Compute NDCG@k.

    Args:
        retrieved_relevance: Relevance scores in retrieval order.
            e.g., [3, 0, 2, 1] means the first result has relevance 3,
            second has 0, third has 2, fourth has 1.
        k: Number of top results to consider.
    """
    actual_dcg = dcg_at_k(retrieved_relevance, k)
    ideal_order = sorted(retrieved_relevance, reverse=True)
    ideal_dcg = dcg_at_k(ideal_order, k)

    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg




def compute_macro_f1(all_predicted, all_gold):
    """Citation-level Macro F1 (competition metric)."""
    f1_scores = []
    for pred, gold in zip(all_predicted, all_gold):
        pred_set = set(pred)
        gold_set = set(gold)
        if not gold_set:
            continue
        tp = len(pred_set & gold_set)
        precision = tp / len(pred_set) if pred_set else 0.0
        recall = tp / len(gold_set) if gold_set else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
    return np.mean(f1_scores) if f1_scores else 0.0


