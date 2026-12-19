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
