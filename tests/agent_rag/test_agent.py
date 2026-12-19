import json
from types import SimpleNamespace

import pytest

from rag.agent_rag.agent import (
    FINAL_PROMPT,
    NO_RELEVANT,
    RETRIEVER_ONLY,
    TOOLS,
    keep_relevant,
    parse_tool_calls,
    run_agent,
)


def tool_call(name, query):
    return f"<tool_call>{json.dumps({'name': name, 'arguments': {'query': query}})}</tool_call>"


class FakeChat:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, messages, tools=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        return self.replies.pop(0)


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def run(self, query, top_k):
        self.calls.append((query, top_k))
        return [SimpleNamespace(page_content=f"chunk {i}", metadata={"page": i}) for i in range(2)]


class FakeSearch:
    def __init__(self):
        self.calls = []

    def run(self, query):
        self.calls.append(query)
        return [{"url": "https://a.com", "content": "alpha"}]


@pytest.fixture
def retriever():
    return FakeRetriever()


@pytest.fixture
def search():
    return FakeSearch()


def reject(query, docs):
    return [(doc, -5.0) for doc in docs]


def test_parse_one_call():
    assert parse_tool_calls(tool_call("retriever", "revenue")) == [
        {"name": "retriever", "arguments": {"query": "revenue"}}
    ]


def test_parse_two_calls_in_order():
    text = tool_call("retriever", "a") + " and " + tool_call("web_search", "b")
    assert [call["name"] for call in parse_tool_calls(text)] == ["retriever", "web_search"]


@pytest.mark.parametrize("block", [
    "not json",
    "[1, 2]",
    '{"name": "calculator", "arguments": {"query": "x"}}',
    '{"name": "retriever", "arguments": {}}',
    '{"name": "retriever", "arguments": {"query": ""}}',
    '{"name": "retriever", "arguments": "revenue"}',
])
def test_parse_drops_bad_calls(block):
    assert parse_tool_calls(f"<tool_call>{block}</tool_call>") == []


def test_parse_keeps_only_query():
    block = '{"name": "retriever", "arguments": {"query": "x", "top_k": 99}}'
    assert parse_tool_calls(f"<tool_call>{block}</tool_call>")[0]["arguments"] == {"query": "x"}


def test_parse_plain_text():
    assert parse_tool_calls("Revenue was $10B.") == []


def test_tools_schema():
    assert [tool["function"]["name"] for tool in TOOLS] == ["retriever", "web_search"]
    for tool in TOOLS:
        assert tool["function"]["parameters"]["required"] == ["query"]


def test_retrieves_before_first_chat(retriever, search):
    chat = FakeChat(["Revenue was $10B."])
    result = run_agent("q", retriever, search, chat)

    assert retriever.calls == [("q", 6)]
    assert result["answer"] == "Revenue was $10B."
    assert result["context"] == ["chunk 0", "chunk 1"]
    assert result["trace"] == [{"step": 1, "tool": "retriever", "query": "q", "kept": 2}]
    assert len(chat.calls) == 1
    assert chat.calls[0]["tools"] == RETRIEVER_ONLY


def test_retriever_step(retriever, search):
    chat = FakeChat([tool_call("retriever", "revenue"), "done"])
    result = run_agent("q", retriever, search, chat, top_k=4)

    assert retriever.calls == [("q", 4), ("revenue", 4)]
    assert search.calls == []
    assert result["answer"] == "done"
    assert result["context"] == ["chunk 0", "chunk 1"] * 2
    assert [doc.metadata["page"] for doc in result["retrieved"]] == [0, 1, 0, 1]
    tool_message = chat.calls[1]["messages"][-1]
    assert tool_message["role"] == "tool"
    assert tool_message["name"] == "retriever"
    assert "[page 0] chunk 0" in tool_message["content"]


def test_search_step(retriever, search):
    chat = FakeChat([tool_call("web_search", "news"), "done"])
    result = run_agent("q", retriever, search, chat, grade=reject)

    assert chat.calls[0]["tools"] == TOOLS
    assert search.calls == ["news"]
    assert retriever.calls == [("q", 6)]
    assert result["context"] == ["alpha"]
    assert result["retrieved"] == []
    assert "[https://a.com] alpha" in chat.calls[1]["messages"][-1]["content"]


def test_both_tools_in_one_reply(retriever, search):
    chat = FakeChat([tool_call("retriever", "a") + tool_call("web_search", "b"), "done"])
    result = run_agent("q", retriever, search, chat, grade=reject)

    assert result["trace"] == [
        {"step": 1, "tool": "retriever", "query": "q", "kept": 0},
        {"step": 2, "tool": "retriever", "query": "a", "kept": 0},
        {"step": 3, "tool": "web_search", "query": "b", "kept": 1},
    ]
    assistant = chat.calls[1]["messages"][4]
    assert assistant["role"] == "assistant"
    assert len(assistant["tool_calls"]) == 2


def test_max_steps_forces_final_answer(retriever, search):
    chat = FakeChat([tool_call("retriever", "a"), "final"])
    result = run_agent("q", retriever, search, chat, max_steps=2)

    assert result["answer"] == "final"
    assert len(chat.calls) == 2
    assert chat.calls[-1]["tools"] is None
    assert chat.calls[-1]["messages"][-1] == {"role": "user", "content": FINAL_PROMPT}
    assert len(result["trace"]) == 2


def test_no_relevant_message(retriever, search):
    chat = FakeChat(["done"])
    run_agent("q", retriever, search, chat, grade=reject)

    assert chat.calls[0]["messages"][-1]["content"] == NO_RELEVANT


def test_web_search_ignored_while_locked(retriever, search):
    chat = FakeChat([tool_call("web_search", "news"), "final"])
    result = run_agent("q", retriever, search, chat)

    assert search.calls == []
    assert result["answer"] == "final"
    assert chat.calls[-1]["tools"] is None


def test_keep_relevant():
    def grade(query, docs):
        return [(doc, score) for doc, score in zip(docs, [2.0, -1.0, 0.5])]

    assert keep_relevant("q", ["a", "b", "c"], None, 0.0) == ["a", "b", "c"]
    assert keep_relevant("q", ["a", "b", "c"], grade, 0.0) == ["a", "c"]