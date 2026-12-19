import numpy as np
from langchain_core.documents import Document

from rag.retrievers.dense import DenseRetriever
from rag.utils import load_documents


class FakeModel:
    def __init__(self, model_name):
        pass

    def encode(self, texts, **kwargs):
        vectors = {
            "Alphabet revenue": [1.0, 0.0],
            "Nvidia expenses": [0.0, 1.0],
            "revenue": [1.0, 0.0],
            "": [1.0, 0.0],
            "A fake question": [1.0, 0.0],
        }
        return np.array([vectors[text] for text in texts], dtype=np.float32)


def test_retrieves_most_similar_document(monkeypatch):
    monkeypatch.setattr(
        "rag.retrievers.dense.SentenceTransformer", FakeModel
    )
    retriever = DenseRetriever()
    docs = [
        Document(page_content="Alphabet revenue"),
        Document(page_content="Nvidia expenses"),
    ]
    retriever.add_documents(docs)

    assert retriever.retrieve("revenue", top_k=1) == [docs[0]]


def test_empty_index_returns_no_results(monkeypatch):
    monkeypatch.setattr(
        "rag.retrievers.dense.SentenceTransformer", FakeModel
    )
    retriever = DenseRetriever()

    assert retriever.retrieve("revenue", top_k=1) == []


def test_retrieves_pdf_document(monkeypatch, pdf_file):
    monkeypatch.setattr(
        "rag.retrievers.dense.SentenceTransformer", FakeModel
    )
    docs = load_documents(str(pdf_file))
    retriever = DenseRetriever()
    retriever.add_documents(docs)

    results = retriever.retrieve("A fake question", top_k=1)

    assert len(docs) == 1
    assert results == [docs[0]]