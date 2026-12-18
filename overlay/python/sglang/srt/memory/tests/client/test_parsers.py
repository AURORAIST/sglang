from sglang.srt.memory.client.parsers import QwenResponseParser


def test_parser_returns_visible_text(tokenizer):
    body = "<think>\nprivate reasoning</think>\nvisible answer"
    parser = QwenResponseParser(tokenizer)

    answer, calls, message = parser.parse(
        [tokenizer.token(body), tokenizer.eos_token_id],
        [tokenizer.token("prompt")],
        thinking=False,
    )

    assert answer == "visible answer"
    assert calls == []
    assert message == {"role": "assistant", "content": body}


def test_parser_extracts_typed_tool_arguments(tokenizer, tool_schema):
    body = (
        "<tool_call>\n<function=lookup>\n"
        "<parameter=city>Paris</parameter>\n"
        "<parameter=count>2</parameter>\n"
        "</function>\n</tool_call>"
    )
    parser = QwenResponseParser(tokenizer)

    _, calls, _ = parser.parse(
        [tokenizer.token(body), tokenizer.eos_token_id],
        [tokenizer.token("prompt")],
        tools=[tool_schema],
    )

    assert len(calls) == 1
    assert calls[0]["id"].startswith("call_")
    assert calls[0]["function"] == {
        "name": "lookup",
        "arguments": {"city": "Paris", "count": 2},
    }
