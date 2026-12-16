import json
from dataclasses import dataclass, field
from pathlib import Path

import pypdf

SEPARATORS = ("\n\n", "\n", " ", "")


@dataclass
class Document:
    page_content: str
    metadata: dict = field(default_factory=dict)


def load_docs(file_path: str | Path) -> list[Document]:
    reader = pypdf.PdfReader(file_path)
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": str(file_path), "page": number},
        )
        for number, page in enumerate(reader.pages)
    ]


def _split(text: str, size: int, overlap: int, separators: tuple[str, ...]) -> list[str]:
    if len(text) <= size:
        return [text]
    sep = next(s for s in separators if s == "" or s in text)
    rest = separators[separators.index(sep) + 1:]
    pieces = text.split(sep) if sep else list(text)

    chunks: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if len(piece) > size:
            if current:
                chunks.append(sep.join(current))
                current = []
            chunks.extend(_split(piece, size, overlap, rest))
            continue
        if current and len(sep.join([*current, piece])) > size:
            chunks.append(sep.join(current))
            while current and (
                len(sep.join(current)) > overlap
                or len(sep.join([*current, piece])) > size
            ):
                current.pop(0)
        current.append(piece)
    if current:
        chunks.append(sep.join(current))
    return chunks


def chunk_text(
    documents: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    return [
        Document(page_content=chunk, metadata=dict(doc.metadata))
        for doc in documents
        for chunk in _split(doc.page_content, chunk_size, chunk_overlap, SEPARATORS)
        if chunk.strip()
    ]


def document_key(document: Document) -> str:
    source = document.metadata.get("source", "")
    page = document.metadata.get("page", "")
    return f"{source}|{page}|{document.page_content}"


def load_gold_set(path: str | Path) -> list[tuple[str, set[tuple[str, int]]]]:
    entries = json.loads(Path(path).read_text())
    return [
        (entry["question"], {(entry["source"], page) for page in entry["pages"]})
        for entry in entries
    ]
