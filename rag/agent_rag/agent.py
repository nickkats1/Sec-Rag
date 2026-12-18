import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rag.agent_rag.prompt import AGENT_SYSTEM_PROMPT, tools
from rag.agent_rag.Tools import RetrieverTool, Search, tool_schema
from rag.agent_rag.generate import chat as default_chat
from rag.metrics.retrieval import pages_from_docs

TOOL_SCHEMAS = [tool_schema(tool) for tool in tools]
WEB_CHARS = 1000
FINAL_PROMPT = (
    "You have used all your steps. Answer now from the evidence above, "
    "or reply exactly: I do not know."
)


def use_tool(
    name: str, query: str, retriever_tool: Any, search_tool: Any
) -> tuple[str, list[tuple[str, int]]]:
    if name == RetrieverTool.name:
        docs = retriever_tool.run(query)
        text = "\n\n".join(
            f"[{Path(doc.metadata['source']).name}, page {doc.metadata['page']}] "
            f"{doc.page_content}"
            for doc in docs
        )
        return text or "No results.", pages_from_docs(docs)
    if name == Search.name:
        rows = search_tool.run(query)
        text = "\n\n".join(
            f"{row.get('title') or ''} | {row.get('url') or ''}\n"
            f"{row['content'][:WEB_CHARS]}"
            for row in rows
            if row.get("content")
        )
        return text or "No results.", []
    raise ValueError(f"There is no tool called {name!r}.")


def _call_tool(
    call: Any, seen: set[tuple[str, str]], retriever_tool: Any, search_tool: Any
) -> tuple[str, str, list[tuple[str, int]]]:
    query = ""
    try:
        args = json.loads(call.function.arguments or "{}")
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("The query is empty.")
        key = (call.function.name, query.casefold())
        if key in seen:
            raise ValueError("You already ran this search. Reword it or answer.")
        seen.add(key)
        text, pages = use_tool(call.function.name, query, retriever_tool, search_tool)
    except Exception as exc:
        return query, f"Error: {exc}", []
    return query, text, pages


def _answer(reply: Any) -> str:
    answer = (reply.content or "").strip()
    if not answer:
        raise ValueError("The model returned an empty answer.")
    return answer


def run_agent(
    question: str,
    retriever_tool: Any,
    search_tool: Any,
    *,
    max_steps: int = 6,
    chat: Callable[..., Any] = default_chat,
) -> tuple[str, list[dict[str, Any]]]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    trace: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for _ in range(max_steps):
        reply = chat(messages, tools=TOOL_SCHEMAS)
        if not reply.tool_calls:
            return _answer(reply), trace

        messages.append(reply.model_dump(exclude_none=True))
        for call in reply.tool_calls:
            query, text, pages = _call_tool(call, seen, retriever_tool, search_tool)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
            trace.append({
                "step": len(trace) + 1,
                "tool": call.function.name,
                "query": query,
                "result": text,
                "document_ids": pages,
            })

    reply = chat([*messages, {"role": "user", "content": FINAL_PROMPT}])
    return _answer(reply), trace
