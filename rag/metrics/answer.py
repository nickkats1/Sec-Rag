import re
from collections import Counter
from typing import Any

from rag.llm import chat
from rag.metrics.generation import _parse_json
from rag.prompts import CORRECTNESS_PROMPT

STOPWORDS = {"a", "an", "the"}


def answer_tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def token_f1(answer: str, reference: str) -> float:
    predicted, expected = answer_tokens(answer), answer_tokens(reference)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    return 2 * overlap / (len(predicted) + len(expected)) if overlap else 0.0


def evaluate_correctness(
    question: str, answer: str, reference: str, judge=None
) -> dict[str, Any]:
    prompt = CORRECTNESS_PROMPT.format(
        question=question, answer=answer, reference=reference
    )
    prompt += '\n\nRespond ONLY with a JSON object: {"reason": str, "score": float}'
    return _parse_json((judge or chat)([{"role": "user", "content": prompt}]).content or "")
