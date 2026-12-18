import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

JUDGE_URL = "https://api.groq.com/openai/v1"
JUDGE_MODEL = "openai/gpt-oss-120b"


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    return OpenAI(
        base_url=os.getenv("JUDGE_BASE_URL", JUDGE_URL),
        api_key=os.getenv("JUDGE_API_KEY") or os.getenv("GROQ_API_KEY"),
        timeout=float(os.getenv("JUDGE_TIMEOUT", "180")),
        max_retries=8,
    )


def judge(messages: list[dict[str, Any]]) -> Any:
    response = _client().chat.completions.create(
        model=os.getenv("JUDGE_MODEL", JUDGE_MODEL),
        messages=messages,
        temperature=0,
        reasoning_effort="low",
    )
    return response.choices[0].message
