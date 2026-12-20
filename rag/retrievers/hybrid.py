from langchain_core.documents import Document

from rag.retrievers.bm25_retriever import BM25Retriever
from rag.retrievers.dense import DenseRetriever


class HybridRetriever:
    """Combine BM25 and dense rankings using weighted rank fusion.

    Args:
        bm25: BM25 retriever, or None to create one.
        dense: Dense retriever, or None to create one.
        bm25_weight: Weight applied to BM25 ranks.
        dense_weight: Weight applied to dense ranks.
        candidates: Number of results requested from each retriever.
        rrf_k: Constant used in reciprocal rank fusion.
    """

    def __init__(
        self,
        bm25: BM25Retriever | None = None,
        dense: DenseRetriever | None = None,
        bm25_weight: float = 0.5,
        dense_weight: float = 0.5,
        candidates: int = 40,
        rrf_k: int = 60,
    ) -> None:
        self.bm25 = bm25 if bm25 is not None else BM25Retriever()
        self.dense = dense if dense is not None else DenseRetriever()
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.candidates = candidates
        self.rrf_k = rrf_k

    def add_documents(self, documents: list[Document]) -> None:
        """Add the same documents to both retrievers."""
        self.bm25.add_documents(documents)
        self.dense.add_documents(documents)

    def retrieve(self, query: str, top_k: int) -> list[Document]:
        """Return up to top_k documents ranked by their combined scores."""
        if top_k < 1:
            return []

        rankings = [
            (
                self.bm25.retrieve(query, top_k=self.candidates),
                self.bm25_weight,
            ),
            (
                self.dense.retrieve(query, top_k=self.candidates),
                self.dense_weight,
            ),
        ]

        scores: dict[int, float] = {}
        documents: dict[int, Document] = {}

        for ranking, weight in rankings:
            if weight <= 0:
                continue

            for rank, doc in enumerate(ranking, start=1):
                key = id(doc)
                documents[key] = doc
                scores[key] = scores.get(key, 0.0) + weight / (
                    self.rrf_k + rank
                )

        ranked_ids = sorted(scores, key=scores.get, reverse=True)
        return [documents[key] for key in ranked_ids[:top_k]]