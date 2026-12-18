import json

from sglang.srt.memory.client.chat_format import (
    ChatFormat,
    QwenChatFormat,
    load_chat_format,
)
from sglang.srt.memory.client.parsers import QwenResponseParser


def test_chat_format_renders_template_options(tokenizer, tool_schema):
    chat_format = ChatFormat(
        tokenizer, chat_template_kwargs={"enable_thinking": True}, model_config={}
    )
    messages = [{"role": "user", "content": "Hello"}]

    rendered = chat_format.render(
        messages,
        generation=True,
        thinking=False,
        system="Rules",
        tools=[tool_schema],
    )

    assert rendered == (
        "<system>Rules</system><user>Hello</user>"
        "<tools>lookup</tools><assistant>"
    )
    assert messages == [{"role": "user", "content": "Hello"}]
    call = tokenizer.template_calls[-1]
    assert call["tokenize"] is False
    assert call["add_generation_prompt"] is True
    assert call["tools"] == [tool_schema]
    assert call["options"] == {
        "enable_thinking": False,
        "preserve_thinking": True,
    }


def test_load_chat_format_uses_core_model_configuration(tmp_path, tokenizer):
    config = {
        "model_type": "memt_qwen3_5_moe",
        "backbone_configs": {"hidden_size": 16},
        "memt": {"memory_size": 32},
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    chat_format, parser = load_chat_format(tmp_path, tokenizer=tokenizer)

    assert isinstance(chat_format, QwenChatFormat)
    assert isinstance(parser, QwenResponseParser)
    assert chat_format.model_config == config
