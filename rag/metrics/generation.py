import json
import re
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.0,
).bind(response_mime_type="application/json")


def _parse_json(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw.strip(), re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in output: {raw[:200]}")
    return json.loads(match.group(0))


def evaluate_faithfulness(answer: str, context: str) -> dict:
    """Use an LLM to judge faithfulness of an answer given context."""
    prompt = f"""You are an evaluation judge. Given the context and the answer,
determine if every claim in the answer is supported by the context.

Context:
{context}

Answer:
{answer}

Respond ONLY with a valid JSON object:
- "faithful": true/false
- "unsupported_claims": list of claims not supported by context
- "score": float from 0.0 to 1.0 (proportion of claims that are supported)
"""
    raw = llm.invoke(prompt).text
    return _parse_json(raw)


def evaluate_relevance(question: str, answer: str) -> dict:
    """Use an LLM to judge if the answer addresses the question."""
    prompt = f"""You are an evaluation judge. Rate how well the answer
addresses the question.

Question: {question}
Answer: {answer}

Respond ONLY with a valid JSON object:
- "relevant": true/false
- "score": float from 0.0 to 1.0
- "reason": brief explanation
"""
    raw = llm.invoke(prompt).text
    return _parse_json(raw)


def hallucination_rate(eval_results: list[dict]) -> float:
    """Compute hallucination rate across evaluated answers."""
    if not eval_results:
        return 0.0
    hallucinated = sum(1 for r in eval_results if not r["faithful"])
    return hallucinated / len(eval_results)
