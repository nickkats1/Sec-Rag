import os
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from rag.metrics.answer import evaluate_correctness, token_f1
from rag.metrics.generation import evaluate_faithfulness, evaluate_relevance
from rag.metrics.retrieval import recall_at_k, reciprocal_rank

load_dotenv()

GROQ_URL = "https://api.groq.com/openai/v1"
JUDGE_MODEL_NAME = "openai/gpt-oss-120b"


@lru_cache(maxsize=1)
def _groq_client() -> OpenAI:
    return OpenAI(base_url=GROQ_URL, api_key=os.getenv("GROQ_API_KEY"), max_retries=5)


def groq_judge(messages: list[dict[str, Any]]) -> Any:
    response = _groq_client().chat.completions.create(
        model=JUDGE_MODEL_NAME, messages=messages, temperature=0
    )
    return response.choices[0].message


def score_run(
    item: dict[str, Any],
    answer: str,
    trace: list[dict[str, Any]],
    k: int = 6,
    judge: Callable[..., Any] = groq_judge,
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
