import faiss
import numpy as np
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer


class DenseRetriever:
    """Retrieve documents using sentence embeddings and FAISS."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        self.model = SentenceTransformer(model_name)
        self.documents: list[Document] = []
        self.index: faiss.Index | None = None

    def add_documents(self, documents: list[Document]) -> None:
        """Embed documents and add them to the index."""
        if not documents:
            return

        vectors = self.model.encode(
            [doc.page_content for doc in documents],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        vectors = np.asarray(vectors, dtype=np.float32)

        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])

        self.index.add(vectors)
        self.documents.extend(documents)

    def retrieve(self, query: str, top_k: int) -> list[Document]:
        """Return up to top_k documents ranked by embedding similarity."""
        if self.index is None or top_k <= 0:
            return []

        vector = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        vector = np.asarray(vector, dtype=np.float32)

        _, positions = self.index.search(
            vector, min(top_k, len(self.documents))
        )
        return [self.documents[i] for i in positions[0] if i >= 0]