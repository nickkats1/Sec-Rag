from langchain_core.documents import Document

from rag.retrievers.hybrid import HybridRetriever

A = Document(page_content="a")
B = Document(page_content="b")
C = Document(page_content="c")


class FixedRetriever:
    def __init__(self, ranking):
        self.ranking = ranking
        self.added = []

    def add_documents(self, documents):
        self.added.extend(documents)

    def retrieve(self, query, top_k):
        return self.ranking[:top_k]


def make_hybrid(bm25_ranking, dense_ranking, **kwargs):
    return HybridRetriever(
        bm25=FixedRetriever(bm25_ranking),
        dense=FixedRetriever(dense_ranking),
        **kwargs,
    )


def test_adds_documents_to_both():
    hybrid = make_hybrid([], [])
    hybrid.add_documents([A, B])

    assert hybrid.bm25.added == [A, B]
    assert hybrid.dense.added == [A, B]


def test_weights_decide_order():
    dense_first = make_hybrid([A], [B], bm25_weight=0.4, dense_weight=0.6)
    bm25_first = make_hybrid([A], [B], bm25_weight=0.6, dense_weight=0.4)

    assert dense_first.retrieve("q", top_k=2) == [B, A]
    assert bm25_first.retrieve("q", top_k=2) == [A, B]


def test_document_found_by_both_is_merged_and_boosted():
    hybrid = make_hybrid([C, A], [B, A], bm25_weight=1.0, dense_weight=1.0)
    results = hybrid.retrieve("q", top_k=10)

    assert results[0] is A
    assert len(results) == 3


def test_zero_weight_drops_retriever():
    hybrid = make_hybrid([A], [B], bm25_weight=0.0)

    assert hybrid.retrieve("q", top_k=5) == [B]


def test_limits_results():
    hybrid = make_hybrid([A, B, C], [A, B, C])

    assert hybrid.retrieve("q", top_k=2) == [A, B]
    assert hybrid.retrieve("q", top_k=0) == []
    assert hybrid.retrieve("q", top_k=-1) == []
