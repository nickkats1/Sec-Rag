
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "meta-llama/Llama-3.1-8B-Instruct" 
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.bfloat16,
    device_map="auto"
)


SYSTEM_PROMPT = (
    "You will be asked questions by the user about SEC 10-K filings. "
    "Answer the user's question using the provided context "
    "the best that you can. If you do not know the answer, "
    "simply state: `I do not know`. Do not make anything up."
)


def generate(query: str, context_chunks: list[str]) -> str:
    if not context_chunks:
        return "I do not know"

    context = "\n".join([f"- {chunk}" for chunk in context_chunks])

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
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            top_k=0.1,
        )

    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[0][prompt_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()