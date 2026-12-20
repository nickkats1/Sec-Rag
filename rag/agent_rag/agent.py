import json
import re

from rag.agent_rag.Tools import RetrieverTool, Search


SYSTEM_PROMPT = (
    "You answer questions about SEC filings.\n"
    f"Passages from {RetrieverTool.name} over the indexed filings come first. "
    f"If they do not answer the question, call {RetrieverTool.name} again with a rewritten query.\n"
    f"{Search.name} is offered only when the filing passages are not enough.\n"
    "Answer only from the passages the tools return and cite the filing page "
    "or URL when available.\n"
    'If the passages do not answer every part of the question, reply exactly: "I do not know."\n'
    "Do not make anything up"
)

FINAL_PROMPT = (
    'No more tool calls. Answer from the passages above, or reply exactly: "I do not know."'
)

NO_RELEVANT = "No relevant passages found. Rewrite the query and try again."

UNKNOWN = "i do not know"

REWRITE_PROMPT = (
    "The passages above do not fully answer the question. Write one better search query "
    "for the missing information. Reply with the query only."
)


def tool_schema(tool):
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": {
                "type": "object",
                "properties": tool.inputs,
                "required": list(tool.inputs),
            },
        },
    }


RETRIEVER_ONLY = [tool_schema(RetrieverTool)]
TOOLS = [tool_schema(RetrieverTool), tool_schema(Search)]
TOOL_NAMES = {RetrieverTool.name, Search.name}


def parse_tool_calls(text):
    calls = []
    for block in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL):
        try:
            call = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(call, dict):
            continue
        arguments = call.get("arguments")
        if (
            call.get("name") in TOOL_NAMES
            and isinstance(arguments, dict)
            and arguments.get("query")
        ):
            calls.append({"name": call["name"], "arguments": {"query": arguments["query"]}})
    return calls


def keep_relevant(query, docs, grade, threshold):
    if grade is None:
        return docs
    return [doc for doc, score in grade(query, docs) if score >= threshold]


def rewrite_query(question, messages, chat):
    query = chat(messages + [{"role": "user", "content": REWRITE_PROMPT}]).strip().strip('"')
    if not query or UNKNOWN in query.lower() or "<tool_call>" in query:
        return question
    return query


def run_agent(
    question,
    retriever,
    search,
    chat,
    grade=None,
    top_k=6,
    max_steps=3,
    min_relevant=2,
    threshold=0.0,
):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    context = []
    retrieved = []
    trace = []
    tools = RETRIEVER_ONLY
    calls = [{"name": RetrieverTool.name, "arguments": {"query": question}}]

    for step in range(max_steps):
        if step > 0:
            reply = chat(messages, tools=tools)
            allowed = {tool["function"]["name"] for tool in tools}
            calls = [call for call in parse_tool_calls(reply) if call["name"] in allowed]

            if not calls:
                if "<tool_call>" in reply:
                    break
                searched = any(step["tool"] == Search.name for step in trace)
                if UNKNOWN not in reply.lower() or searched:
                    return {"answer": reply, "context": context, "retrieved": retrieved, "trace": trace}
                query = rewrite_query(question, messages, chat)
                calls = [
                    {"name": name, "arguments": {"query": query}}
                    for name in (RetrieverTool.name, Search.name)
                ]

        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": call} for call in calls],
        })

        for call in calls:
            query = call["arguments"]["query"]
            if call["name"] == RetrieverTool.name:
                docs = keep_relevant(query, retriever.run(query, top_k), grade, threshold)
                retrieved.extend(docs)
                texts = [doc.page_content for doc in docs]
                shown = [f"[page {doc.metadata['page']}] {doc.page_content}" for doc in docs]
            else:
                rows = search.run(query)
                texts = [row["content"] for row in rows]
                shown = [f"[{row['url']}] {row['content']}" for row in rows]

            context.extend(texts)
            trace.append({"step": len(trace) + 1, "tool": call["name"], "query": query, "kept": len(texts)})
            messages.append({
                "role": "tool",
                "name": call["name"],
                "content": "\n\n".join(shown) or NO_RELEVANT,
            })

        if len(retrieved) < min_relevant:
            tools = TOOLS

    messages.append({"role": "user", "content": FINAL_PROMPT})
    answer = chat(messages)
    return {"answer": answer, "context": context, "retrieved": retrieved, "trace": trace}