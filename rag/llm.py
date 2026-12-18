import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
HF_URL = "https://router.huggingface.co/v1"
DEFAULT_MODEL = "gemini-3.5-flash-lite"


def _api_key(base_url: str) -> str | None:
    if os.getenv("LLM_API_KEY"):
        return os.getenv("LLM_API_KEY")
    if base_url == HF_URL:
        return os.getenv("HF_TOKEN")
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    base_url = os.getenv("LLM_BASE_URL", GEMINI_URL)
    return OpenAI(base_url=base_url, api_key=_api_key(base_url), max_retries=5)


def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    model: str | None = None,
) -> Any:
    kwargs: dict[str, Any] = {
        "model": model or os.getenv("LLM_MODEL", DEFAULT_MODEL),
        "messages": messages,
    }
    if tools:
        kwargs["tools"] = tools
    return get_client().chat.completions.create(**kwargs).choices[0].message
