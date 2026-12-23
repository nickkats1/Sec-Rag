import pytest
import torch

from rag import model_utils
from rag.model_utils import SYSTEM_PROMPT, chat, generate


class Inputs(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    eos_token_id = 0

    def __init__(self, prompt_len=3):
        self.prompt_len = prompt_len
        self.messages = None
        self.decoded_ids = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.template_kwargs = kwargs
        return "prompt"

    def __call__(self, text, **kwargs):
        return Inputs(input_ids=torch.ones(1, self.prompt_len, dtype=torch.long))

    def decode(self, ids, **kwargs):
        self.decoded_ids = ids.tolist()
        return "  Revenue was $10 million.  "


class FakeModel:
    device = "cpu"

    def __init__(self):
        self.kwargs = None

    def generate(self, input_ids, **kwargs):
        self.kwargs = kwargs
        new_ids = torch.tensor([[7, 8]])
        return torch.cat([input_ids, new_ids], dim=1)


@pytest.fixture
def fakes(monkeypatch):
    tokenizer, model = FakeTokenizer(), FakeModel()
    names = []

    def fake_load_model(model_name):
        names.append(model_name)
        return tokenizer, model

    monkeypatch.setattr(model_utils, "_load_model", fake_load_model)
    return tokenizer, model, names


def test_empty_query_returns_i_do_not_know(fakes):
    assert generate("  ", ["chunk"]) == "I do not know"


def test_no_chunks_returns_i_do_not_know(fakes):
    _, _, names = fakes

    assert generate("q", ["", "  "]) == "I do not know"
    assert names == []


def test_returns_only_new_tokens(fakes):
    tokenizer, _, _ = fakes

    assert generate("What was revenue?", ["Revenue was $10 million."]) == (
        "Revenue was $10 million."
    )
    assert tokenizer.decoded_ids == [7, 8]


def test_prompt_has_system_context_and_question(fakes):
    tokenizer, _, _ = fakes
    generate("What was revenue?", [" chunk one ", "chunk two"])

    system, user = tokenizer.messages
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    assert "- chunk one\n- chunk two" in user["content"]
    assert "What was revenue?" in user["content"]


def test_long_prompt_raises(fakes):
    tokenizer, _, _ = fakes
    tokenizer.prompt_len = model_utils.MAX_PROMPT_TOKENS + 1

    with pytest.raises(ValueError):
        generate("q", ["chunk"])


def test_generate_kwargs(fakes):
    _, model, _ = fakes
    generate("q", ["chunk"], max_new_tokens=32)

    assert model.kwargs["max_new_tokens"] == 32
    assert model.kwargs["temperature"] == 0.1
    assert model.kwargs["pad_token_id"] == FakeTokenizer.eos_token_id


def test_model_name_from_env(fakes, monkeypatch):
    _, _, names = fakes
    monkeypatch.setenv("HF_GENERATE_MODEL", "my/model")
    generate("q", ["chunk"])

    assert names == ["my/model"]


MESSAGES = [{"role": "user", "content": "What was revenue?"}]


def test_chat_returns_only_new_tokens(fakes):
    tokenizer, _, _ = fakes

    assert chat(MESSAGES) == "Revenue was $10 million."
    assert tokenizer.decoded_ids == [7, 8]


def test_chat_passes_messages_and_tools(fakes):
    tokenizer, _, _ = fakes
    tools = [{"type": "function", "function": {"name": "search"}}]
    chat(MESSAGES, tools=tools)

    assert tokenizer.messages == MESSAGES
    assert tokenizer.template_kwargs["tools"] == tools


def test_chat_no_tools_passes_none(fakes):
    tokenizer, _, _ = fakes
    chat(MESSAGES)

    assert tokenizer.template_kwargs["tools"] is None


def test_chat_is_greedy(fakes):
    _, model, _ = fakes
    chat(MESSAGES)

    assert model.kwargs["do_sample"] is False
    assert "temperature" not in model.kwargs
    assert model.kwargs["max_new_tokens"] == 256


def test_chat_long_prompt_raises(fakes):
    tokenizer, _, _ = fakes
    tokenizer.prompt_len = model_utils.MAX_PROMPT_TOKENS + 1

    with pytest.raises(ValueError):
        chat(MESSAGES)


def test_chat_model_name_from_env(fakes, monkeypatch):
    _, _, names = fakes
    monkeypatch.setenv("HF_GENERATE_MODEL", "my/model")
    chat(MESSAGES)

    assert names == ["my/model"]


@pytest.fixture
def loader_backend(monkeypatch):
    """Exercise the real cached loader without downloading model weights."""
    from unittest.mock import Mock

    tokenizer, model = FakeTokenizer(), FakeModel()
    model.eval = Mock(return_value=model)
    tokenizer_load = Mock(return_value=tokenizer)
    model_load = Mock(return_value=model)
    monkeypatch.setattr(model_utils.AutoTokenizer, "from_pretrained", tokenizer_load)
    monkeypatch.setattr(model_utils.AutoModelForCausalLM, "from_pretrained", model_load)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model_utils._load_model.cache_clear()
    try:
        yield tokenizer, model, tokenizer_load, model_load
    finally:
        model_utils._load_model.cache_clear()


@pytest.mark.parametrize(
    "bf16_supported, expected_dtype",
    [(True, torch.bfloat16), (False, torch.float16)],
)
def test_cuda_loader_quantizes_at_load_time(
    loader_backend, monkeypatch, bf16_supported, expected_dtype
):
    tokenizer, model, tokenizer_load, model_load = loader_backend
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: bf16_supported)
    # Construct the real config even on CPU CI without bitsandbytes installed.
    import importlib.metadata

    real_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata, "version",
        lambda name: "0.51.0" if name == "bitsandbytes" else real_version(name),
    )

    assert model_utils._load_model("my/model") == (tokenizer, model)
    tokenizer_load.assert_called_once_with("my/model")
    model_load.assert_called_once()
    assert model_load.call_args.args == ("my/model",)
    kwargs = model_load.call_args.kwargs
    config = kwargs["quantization_config"]
    assert config.load_in_4bit is True
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_use_double_quant is True
    assert config.bnb_4bit_compute_dtype == expected_dtype
    assert kwargs["dtype"] == expected_dtype
    assert kwargs["device_map"] == "auto"
    model.eval.assert_called_once_with()


def test_cpu_loader_preserves_unquantized_loading(loader_backend):
    tokenizer, model, tokenizer_load, model_load = loader_backend

    assert model_utils._load_model("my/model") == (tokenizer, model)
    tokenizer_load.assert_called_once_with("my/model")
    model_load.assert_called_once_with("my/model")
    model.eval.assert_called_once_with()


def test_warmup_generate_and_chat_share_cached_model(loader_backend, monkeypatch):
    tokenizer, model, tokenizer_load, model_load = loader_backend
    monkeypatch.setenv("HF_GENERATE_MODEL", "my/model")

    first = model_utils._load_model("my/model")
    assert model_utils._load_model("my/model") is first
    assert first == (tokenizer, model)
    assert generate("What was revenue?", ["Revenue was $10 million."])
    assert chat(MESSAGES)
    tokenizer_load.assert_called_once_with("my/model")
    model_load.assert_called_once_with("my/model")


def test_failed_model_load_can_be_retried(loader_backend):
    tokenizer, model, _, model_load = loader_backend
    model_load.side_effect = [RuntimeError("load failed"), model]

    with pytest.raises(RuntimeError, match="load failed"):
        model_utils._load_model("my/model")
    assert model_utils._load_model("my/model") == (tokenizer, model)
    assert model_load.call_count == 2


@pytest.mark.parametrize("max_steps", [2, 3])
def test_agent_chat_reuses_warmed_model_across_tool_turns(
    loader_backend, monkeypatch, max_steps
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from rag.agent_rag.agent import RETRIEVER_ONLY, run_agent

    tokenizer, model, tokenizer_load, model_load = loader_backend
    monkeypatch.setenv("HF_GENERATE_MODEL", "my/model")
    model_utils._load_model("my/model")
    generate("What was revenue?", ["Revenue was $10 million."])

    tokenizer.decode = Mock(side_effect=[
        '<tool_call>{"name": "retriever", "arguments": {"query": "revenue"}}</tool_call>',
        "Revenue was $10 million.",
        "Revenue was $10 million.",
    ])
    tokenizer.apply_chat_template = Mock(wraps=tokenizer.apply_chat_template)
    model.generate = Mock(wraps=model.generate)
    docs = [SimpleNamespace(page_content="Revenue was $10 million.", metadata={"page": 1})]
    retriever = SimpleNamespace(run=Mock(return_value=docs))
    search = SimpleNamespace(run=Mock(side_effect=AssertionError("Unexpected web search")))

    result = run_agent(
        "What was revenue?", retriever, search, model_utils.chat,
        max_steps=max_steps, min_relevant=1,
    )
    again = run_agent(
        "What was revenue?", retriever, search, model_utils.chat, min_relevant=1,
    )

    assert result["answer"] == again["answer"] == "Revenue was $10 million."
    assert [step["query"] for step in result["trace"]] == ["What was revenue?", "revenue"]
    assert len(again["trace"]) == 1
    search.run.assert_not_called()
    templates = tokenizer.apply_chat_template.call_args_list
    assert len(templates) == 3
    assert templates[0].kwargs["tools"] == RETRIEVER_ONLY
    assert templates[1].kwargs["tools"] == (None if max_steps == 2 else RETRIEVER_ONLY)
    assert any(msg["role"] == "tool" for msg in templates[1].args[0])
    assert model.generate.call_count == 3
    assert all(call.kwargs["do_sample"] is False for call in model.generate.call_args_list)
    tokenizer_load.assert_called_once_with("my/model")
    model_load.assert_called_once_with("my/model")
    model.eval.assert_called_once_with()
