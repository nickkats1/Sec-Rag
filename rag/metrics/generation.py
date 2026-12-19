from openai import OpenAI

client = OpenAI()

def evaluate_faithfulness(answer: str, context: str) -> dict:
    """Use an LLM to judge faithfulness of an answer given context."""
    prompt = f"""You are an evaluation judge. Given the context and the answer,
determine if every claim in the answer is supported by the context.

Context:
{context}

Answer:
{answer}

Respond with a JSON object:
- "faithful": true/false
- "unsupported_claims": list of claims not supported by context
- "score": float from 0.0 to 1.0 (proportion of claims that are supported)
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    import json
    return json.loads(response.choices[0].message.content)



def evaluate_relevance(question: str, answer: str) -> dict:
    """Use an LLM to judge if the answer addresses the question."""
    prompt = f"""You are an evaluation judge. Rate how well the answer
addresses the question.

Question: {question}
Answer: {answer}

Respond with a JSON object:
- "relevant": true/false
- "score": float from 0.0 to 1.0
- "reason": brief explanation
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    import json
    return json.loads(response.choices[0].message.content)


def hallucination_rate(eval_results: list[dict]) -> float:
    """Compute hallucination rate across evaluated answers."""
    hallucinated = sum(1 for r in eval_results if not r["faithful"])
    return hallucinated / len(eval_results)

