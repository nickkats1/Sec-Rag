from langchain_core.documents import Document

from rag.utils import chunk, load_documents


def test_load_documents(pdf_file):
    documents = load_documents(pdf_file)

    assert documents
    assert isinstance(documents[0].page_content, str)


def test_chunk_documents():
    docs = [
        Document(
            page_content="financial report " * 50,
            metadata={"page": 0},
        )
    ]

    chunks = chunk(docs, chunk_size=300, chunk_overlap=30)

    assert len(chunks) > 1
    assert all(len(doc.page_content) <= 300 for doc in chunks)
    assert all(doc.metadata["page"] == 0 for doc in chunks)
