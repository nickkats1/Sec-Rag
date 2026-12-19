
from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

reranker = CrossEncoder(MODEL_NAME)

def rerank_candidates(query, candidates):
    """Rerank (citation, text) candidates with a cross-encoder."""
    if not candidates:
        return []
    pairs = [[query, text] for _, text in candidates]
    scores = reranker.predict(pairs, batch_size=32)
    scored = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [(cit, sc) for (cit, _), sc in scored]