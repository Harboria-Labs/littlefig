import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from little_fig.engine.model import ARCH_TARGET_MODULES, _resolve_arch
from little_fig.engine.trainer import FigTrainer


def test_qwen35_architecture_uses_hybrid_attention_and_mlp_targets():
    targets = ARCH_TARGET_MODULES["qwen3_5"]
    for required in (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
        "gate_proj", "up_proj", "down_proj",
    ):
        assert required in targets


def test_qwen35_architecture_detected_from_model_id():
    assert _resolve_arch("huihui-ai/Huihui-Qwen3.5-0.8B-abliterated") == "qwen3_5"


def test_hf_config_model_type_takes_precedence():
    assert _resolve_arch("some-community-model", SimpleNamespace(model_type="qwen3_5")) == "qwen3_5"


class OffsetTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        if tokenize:
            raise TypeError("This fake template does not implement assistant masks")
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return text

    def __call__(self, text, truncation=True, max_length=None, return_offsets_mapping=False):
        text = text[:max_length] if max_length else text
        ids = [ord(char) for char in text]
        result = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return result


def test_chat_training_masks_user_and_system_prompt_tokens():
    trainer = object.__new__(FigTrainer)
    messages = [
        {"role": "system", "content": "You are an OSP engineering assistant."},
        {"role": "user", "content": "Find the route endpoints."},
        {"role": "assistant", "content": '{"origin":"T2778","destination":"T2678"}'},
    ]
    result = trainer._tokenize_messages([{"messages": messages}], OffsetTokenizer(), 2048)[0]
    supervised = "".join(chr(token) for token, label in zip(result["input_ids"], result["labels"]) if label != -100)
    assert supervised == messages[-1]["content"]
    assert len(result["input_ids"]) == len(result["labels"])
    assert all(label == -100 for token, label in zip(result["input_ids"], result["labels"]) if chr(token) in "You")


def test_chat_training_rejects_examples_without_assistant_reply():
    trainer = object.__new__(FigTrainer)
    messages = [{"role": "user", "content": "What is the route?"}]
    try:
        trainer._tokenize_messages([{"messages": messages}], OffsetTokenizer(), 512)
    except ValueError as exc:
        assert "No assistant response tokens" in str(exc)
    else:
        raise AssertionError("Expected an example without assistant content to be rejected")
