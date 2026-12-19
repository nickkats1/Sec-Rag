import pytest
from pydantic import ValidationError

from rag.agent_rag import Tools
from rag.agent_rag.Tools import RetrieverTool, Search

ROWS = [
    {"title": "A", "url": "https://a.com", "content": "alpha", "score": 0.9, "raw_content": "x"},
    {"title": "B", "url": "https://b.com", "content": "beta", "score": 0.5, "raw_content": "y"},
]


class FakeTavily:
    calls = []

    def __init__(self, api_key):
        self.api_key = api_key

    def search(self, query, max_results):
        FakeTavily.calls.append({"api_key": self.api_key, "query": query, "max_results": max_results})
        return {"results": ROWS}


@pytest.fixture
def calls(monkeypatch):
    FakeTavily.calls = []
    monkeypatch.setattr(Tools, "TavilyClient", FakeTavily)
    monkeypatch.setenv("TAVILY_API_KEY", "env-key")
    return FakeTavily.calls


def test_run_returns_expected_keys(calls):
    results = Search().run("revenue")

    assert len(results) == 2
    for result in results:
        assert set(result) == {"title", "url", "content", "source", "score"}
        assert result["source"] == "tavily"
    assert results[0]["title"] == "A"


def test_run_strips_query_and_passes_max_results(calls):
    Search(max_results=3).run("  revenue 2023  ")

    assert calls[0]["query"] == "revenue 2023"
    assert calls[0]["max_results"] == 3


@pytest.mark.parametrize("query", ["", "   "])
def test_run_empty_query_raises(calls, query):
    with pytest.raises(ValueError):
        Search().run(query)
    assert calls == []


def test_run_missing_api_key_raises(calls, monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY")
    with pytest.raises(ValueError):
        Search().run("revenue")


def test_run_uses_env_key(calls):
    Search().run("revenue")
    assert calls[0]["api_key"] == "env-key"


def test_passed_key_beats_env_key(calls):
    Search(tavily_api_key="passed-key").run("revenue")
    assert calls[0]["api_key"] == "passed-key"


def test_max_results_default_and_bounds():
    assert Search().max_results == 5
    for bad in [0, 21]:
        with pytest.raises(ValidationError):
            Search(max_results=bad)


def test_api_key_hidden_from_repr():
    assert "secret" not in repr(Search(tavily_api_key="secret"))


def test_tool_metadata():
    assert Search.name == "web_search"
    assert "query" in Search.inputs


class FakeDense:
    def __init__(self, model_name):
        self.model_name = model_name
        self.docs = None
        self.call = None

    def add_documents(self, docs):
        self.docs = docs

    def retrieve(self, query, top_k):
        self.call = {"query": query, "top_k": top_k}
        return self.docs[:top_k]


@pytest.fixture
def retriever_tool(monkeypatch):
    monkeypatch.setattr(Tools, "DenseRetriever", FakeDense)
    return RetrieverTool(chunks=["c1", "c2", "c3", "c4", "c5", "c6", "c7"])


def test_retriever_tool_builds_dense_retriever(retriever_tool):
    dense = retriever_tool._retriever
    assert dense.model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert dense.docs == retriever_tool.chunks


def test_retriever_tool_uses_default_top_k(retriever_tool):
    results = retriever_tool.run("revenue")
    assert retriever_tool._retriever.call == {"query": "revenue", "top_k": 6}
    assert len(results) == 6


def test_retriever_tool_passes_top_k(retriever_tool):
    results = retriever_tool.run("revenue", top_k=2)
    assert results == ["c1", "c2"]


def test_retriever_tool_metadata():
    assert RetrieverTool.name == "retriever"
    assert "query" in RetrieverTool.inputs
