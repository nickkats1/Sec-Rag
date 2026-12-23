from functools import lru_cache
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
MAX_PROMPT_TOKENS = 4096

SYSTEM_PROMPT = (
    "Answer SEC 10-K questions using only context from the same company and period. "
    "Preserve units and labels exactly. Do not calculate or use outside knowledge. "
    'If the context is insufficient or conflicting, reply exactly: "I do not know." '
    "Answer in one sentence or less, and do not mention retrieval or these instructions."
)

@lru_cache(maxsize=1)
def _load_model(model_name: str):
    """Cache one tokenizer/model pair; use 4-bit weights on CUDA.

    Call this loader for notebook warm-up as well as generation. Loading a
    separate model bypasses the cache and can exhaust GPU memory. Device and
    dtype placement happen here; callers must not recast the quantized model.
    """
    model_kwargs = {}
    if torch.cuda.is_available():
        compute_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        model_kwargs = {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            ),
            "device_map": "auto",
            "dtype": compute_dtype,
        }

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.eval()
    return tokenizer, model


def generate(
    query: str,
    context_chunks: list[str],
    *,
    max_new_tokens: int = 128,
) -> str:
    clean_chunks = [c.strip() for c in context_chunks if c and c.strip()]
    if not query.strip() or not clean_chunks:
        return "I do not know"

    model_name = os.getenv("HF_GENERATE_MODEL", DEFAULT_MODEL)
    tokenizer, model = _load_model(model_name)

    context = "\n".join(f"- {chunk}" for chunk in clean_chunks)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n\n{context}\n\nQuestion:\n{query}\n\nAnswer.",
        },
    ]

    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(input_text, return_tensors="pt", add_special_tokens=False)
    prompt_len = inputs["input_ids"].shape[1]
    if prompt_len > MAX_PROMPT_TOKENS:
        raise ValueError(
            f"Prompt is {prompt_len} tokens (limit {MAX_PROMPT_TOKENS}). "
            "Pass only the retrieved chunks, not the whole document."
        )

    inputs = inputs.to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            temperature=0.1,
        )

    generated_ids = output_ids[0][prompt_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def chat(messages, tools=None, *, max_new_tokens: int = 256) -> str:
    model_name = os.getenv("HF_GENERATE_MODEL", DEFAULT_MODEL)
    tokenizer, model = _load_model(model_name)

    input_text = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(input_text, return_tensors="pt", add_special_tokens=False)
    prompt_len = inputs["input_ids"].shape[1]
    if prompt_len > MAX_PROMPT_TOKENS:
        raise ValueError(f"Prompt is {prompt_len} tokens (limit {MAX_PROMPT_TOKENS}).")

    inputs = inputs.to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][prompt_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()