from collections.abc import Callable
from functools import lru_cache
from typing import Any

import torch
from openai.types.chat import ChatCompletionMessage
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag.agent_rag.generate import complete
from rag.metrics.answer import evaluate_correctness, token_f1
from rag.metrics.generation import evaluate_faithfulness, evaluate_relevance
from rag.metrics.retrieval import recall_at_k, reciprocal_rank


JUDGE_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
JUDGE_MAX_PROMPT_TOKENS = 8192



model = AutoModelForCausalLM.from_pretrained(
    JUDGE_MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL_NAME)




def local_judge(messages: list[dict[str, Any]]) -> ChatCompletionMessage:
    reply = complete(
        tokenizer, model, messages, 128, max_prompt_tokens=JUDGE_MAX_PROMPT_TOKENS
    )
    return ChatCompletionMessage(role="assistant", content=reply)


def score_run(
    item: dict[str, Any],
    answer: str,
    trace: list[dict[str, Any]],
    k: int = 6,
    judge: Callable[..., Any] = local_judge,
) -> dict[str, Any]:
    relevant = {(item["source"], page) for page in item["pages"]}
    ranked = list(dict.fromkeys(
        doc_id for step in trace for doc_id in step.get("document_ids", [])
    ))
    context = "\n\n".join(str(step["result"]) for step in trace) or "No evidence."
    faithfulness = evaluate_faithfulness(answer, context, judge=judge)

    return {
        "id": item.get("id", item["question"][:40]),
        "question": item["question"],
        "gold": item["answer"],
        "answer": answer,
        "correct": float(
            evaluate_correctness(
                item["question"], answer, item["answer"], judge=judge
            )["score"]
        ),
        "f1": token_f1(answer, item["answer"]),
        "faithful": bool(faithfulness["faithful"]),
        "faithfulness": float(faithfulness["score"]),
        "relevance": float(evaluate_relevance(item["question"], answer, judge=judge)["score"]),
        "recall": recall_at_k(ranked, relevant, k),
        "rr": reciprocal_rank(ranked, relevant),
        "searches": len(trace),
        "used_web": any(step["tool"] == "web_search" for step in trace),
    }
