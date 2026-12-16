from rag.config import CFG
from rag.data_utils import Document, chunk_text, load_docs, load_gold_set


class TestDocumentsLoad:
    def test_loads_pdf(self, pdf_file):
        documents = load_docs(pdf_file)

        assert len(documents) == 1
        assert documents[0].metadata == {"source": str(pdf_file), "page": 0}


class TestChunker:
    def test_short_text_stays_whole(self):
        doc = Document(page_content="revenue grew", metadata={"page": 3})

        assert chunk_text([doc], chunk_size=50, chunk_overlap=5) == [doc]

    def test_chunks_respect_size_and_keep_metadata(self):
        text = " ".join(f"word{i}" for i in range(100))
        doc = Document(page_content=text, metadata={"source": "a.pdf", "page": 2})

        chunks = chunk_text([doc], chunk_size=50, chunk_overlap=12)

        assert len(chunks) > 1
        assert all(len(c.page_content) <= 50 for c in chunks)
        assert all(c.metadata == doc.metadata for c in chunks)
        assert all(w in {w for c in chunks for w in c.page_content.split()}
                   for w in text.split())

    def test_neighbouring_chunks_overlap(self):
        text = " ".join(f"word{i}" for i in range(100))
        doc = Document(page_content=text)

        chunks = chunk_text([doc], chunk_size=50, chunk_overlap=12)

        for left, right in zip(chunks, chunks[1:]):
            assert right.page_content.split()[0] in left.page_content.split()

    def test_prefers_paragraph_breaks(self):
        doc = Document(page_content="first paragraph\n\nsecond paragraph")

        chunks = chunk_text([doc], chunk_size=20, chunk_overlap=0)

        assert [c.page_content for c in chunks] == ["first paragraph", "second paragraph"]

    def test_metadata_is_copied_not_shared(self):
        doc = Document(page_content="a b c d e f g h", metadata={"page": 0})

        chunks = chunk_text([doc], chunk_size=3, chunk_overlap=0)
        chunks[0].metadata["page"] = 9

        assert doc.metadata["page"] == 0
        assert chunks[1].metadata["page"] == 0


class TestGoldSet:
    def test_loads_questions_and_labels(self, tmp_path):
        path = tmp_path / "gold.json"
        path.write_text(
            '[{"question": "q1", "source": "a.pdf", "pages": [3, 5]}]'
        )

        assert load_gold_set(path) == [("q1", {("a.pdf", 3), ("a.pdf", 5)})]

    def test_project_gold_set_has_labels(self):
        gold = load_gold_set(CFG.gold_set)

        assert gold
        assert all(question and labels for question, labels in gold)
