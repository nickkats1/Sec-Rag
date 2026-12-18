import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from openai.types.chat import ChatCompletionMessage
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag.agent_rag.prompt import SYSTEM_PROMPT
from rag.agent_rag.Tools import RetrieverTool, Search

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
MAX_PROMPT_TOKENS = 4096
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)



tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)



def complete(
    tokenizer: Any,
    model: Any,
    messages: list[dict[str, Any]],
    max_new_tokens: int,
    tools: list[dict[str, Any]] | None = None,
    max_prompt_tokens: int = MAX_PROMPT_TOKENS,
) -> str:
    text = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    prompt_len = inputs["input_ids"].shape[1]

    if prompt_len > max_prompt_tokens:
        raise ValueError(
            f"Prompt exceeds {max_prompt_tokens} tokens; reduce tool results."
        )

    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True).strip()


def rag_agent(prompt: str, max_new_tokens: int = 192) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    return complete(tokenizer, model, messages, max_new_tokens)


def _plain(message: dict[str, Any]) -> dict[str, Any]:
    if not message.get("tool_calls"):
        return message
    calls = [
        {
            "type": "function",
            "function": {
                "name": call["function"]["name"],
                "arguments": json.loads(call["function"]["arguments"] or "{}"),
            },
        }
        for call in message["tool_calls"]
    ]
    return {**message, "tool_calls": calls}


def _to_message(text: str) -> ChatCompletionMessage:
    blocks = TOOL_CALL.findall(text) or ([text] if text.startswith("{") else [])
    calls = []
    for block in blocks:
        try:
            call = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(call, dict) or not call.get("name"):
            continue
        arguments = call.get("arguments", call.get("parameters", {}))
        calls.append({
            "id": f"call_{len(calls)}",
            "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(arguments)},
        })
    content = TOOL_CALL.sub("", text).strip() if calls else text
    return ChatCompletionMessage.model_validate({
        "role": "assistant",
        "content": content or None,
        "tool_calls": calls or None,
    })


def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_new_tokens: int = 256,
) -> ChatCompletionMessage:
    reply = complete(
        tokenizer, model, [_plain(m) for m in messages], max_new_tokens, tools
    )
    return _to_message(reply)


def answer_with_tools(
    question: str,
    retriever_tool: RetrieverTool,
    search_tool: Search,
    return_trace: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    docs = retriever_tool.run(question, top_k=6)
    db_context = "\n\n".join(doc.page_content[:1200] for doc in docs)

    trace: list[dict[str, Any]] = [{
        "step": 1,
        "tool": "retriever",
        "query": question,
        "result": db_context,
        "document_ids": [
            (Path(doc.metadata["source"]).name, int(doc.metadata["page"]))
            for doc in docs
        ],
    }]

    web_query = rag_agent(
        "Write one short web search query to verify this question. "
        f"Keep the company and fiscal year. Output only the query.\n\n{question}",
        max_new_tokens=80,
    )
    if not web_query:
        raise ValueError("Llama produced an empty web search query.")

    web_rows = search_tool.run(web_query)
    web_context = "\n\n".join(
        f"{r.get('title', '')} | {r.get('url', '')}\n"
        f"{(r.get('content') or '')[:1000]}"
        for r in web_rows
        if r.get("content")
    )
    trace.append({
        "step": 2,
        "tool": "web_search",
        "query": web_query,
        "result": web_context,
    })

    answer = rag_agent(
        f"Question: {question}\n\n"
        f"Local filing evidence:\n{db_context or 'No results.'}\n\n"
        f"Web evidence:\n{web_context or 'No results.'}\n\n"
        "Answer concisely. Say if web evidence is missing or conflicts. "
        "Include a supporting URL if available."
    )
    if not answer:
        raise ValueError("Llama produced an empty answer.")

    return (answer, trace) if return_trace else (answer, [])
