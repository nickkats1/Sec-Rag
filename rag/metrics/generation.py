import json
import re
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0.0,
).bind(response_mime_type="application/json")


def _salvage(text: str) -> dict:
    result = {}
    score = re.search(r'"score"\s*:\s*([0-9]*\.?[0-9]+)', text)
    if score:
        result["score"] = float(score.group(1))
    faithful = re.search(r'"faithful"\s*:\s*(true|false)', text)
    if faithful:
        result["faithful"] = faithful.group(1) == "true"
    if "score" not in result:
        raise ValueError(f"Could not read a score from output: {text[:200]}")
    result.setdefault("faithful", result["score"] >= 1.0)
    return result


def _parse_json(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw.strip(), re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in output: {raw[:200]}")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return _salvage(match.group(0))


def _ask(prompt: str, judge=None) -> dict:
    if judge is None:
        raw = llm.invoke(prompt).text
    else:
        raw = judge([{"role": "user", "content": prompt}]).content or ""
    return _parse_json(raw)


def evaluate_faithfulness(answer: str, context: str, judge=None) -> dict:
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
    return _ask(prompt, judge)


def evaluate_relevance(question: str, answer: str, judge=None) -> dict:
    prompt = f"""You are an evaluation judge. Rate how well the answer
addresses the question.

Question: {question}
Answer: {answer}

Respond ONLY with a valid JSON object:
- "relevant": true/false
- "score": float from 0.0 to 1.0
- "reason": brief explanation
"""
    return _ask(prompt, judge)


def hallucination_rate(eval_results: list[dict]) -> float:
    if not eval_results:
        return 0.0
    hallucinated = sum(1 for r in eval_results if not r["faithful"])
    return hallucinated / len(eval_results)