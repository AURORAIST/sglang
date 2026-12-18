from collections import defaultdict
from copy import deepcopy

import pytest
from sglang.srt.memory.protocol import HTTP_PROTOCOL, TransactionStatus


class FakeTokenizer:
    def __init__(self):
        self.eos_token_id = 0
        self.bos_token_id = 1
        self.chat_template = "fake-template"
        self.name_or_path = "<fake>"
        self._ids = {"<eos>": 0, "<bos>": 1}
        self._texts = {0: "<eos>", 1: "<bos>"}
        self.template_calls = []

    def token(self, value):
        if value not in self._ids:
            token_id = len(self._ids)
            self._ids[value] = token_id
            self._texts[token_id] = value
        return self._ids[value]

    def encode(self, value, *, add_special_tokens=False):
        return [self.token(value)]

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join(self._texts[token_id] for token_id in ids)

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, tools, **options
    ):
        self.template_calls.append(
            {
                "messages": deepcopy(messages),
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "tools": deepcopy(tools),
                "options": deepcopy(options),
            }
        )
        rendered = "".join(
            f"<{message['role']}>{message.get('content', '')}</{message['role']}>"
            for message in messages
        )
        if tools:
            names = ",".join(tool["function"]["name"] for tool in tools)
            rendered += f"<tools>{names}</tools>"
        if add_generation_prompt:
            rendered += "<assistant>"
        return rendered


class FakeTransport:
    def __init__(self):
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(deepcopy(payload))
        return {
            "output_ids": [1],
            "meta_info": {
                "id": payload["rid"],
                "finish_reason": {"type": "stop"},
            },
        }


class FakeControl:
    def __init__(self):
        self.calls = []
        self.failures = defaultdict(list)
        self.status = TransactionStatus.PUBLISHED
        self.transaction = None
        self._lease_count = 0

    def fail_next(self, action, error):
        self.failures[action].append(error)

    def __call__(self, payload):
        self.calls.append(deepcopy(payload))
        action = payload["action"]
        if self.failures[action]:
            raise self.failures[action].pop(0)
        if action == "acquire":
            self._lease_count += 1
            return {"lease": f"lease-{self._lease_count}"}
        if action == "create":
            return {"epoch": payload.get("epoch")}
        if action == "begin":
            self.transaction = payload["transaction"]
        if action == "status":
            return {"transaction": self.transaction, "status": self.status}
        return {}


class FakeCapabilities:
    def __init__(self):
        self.calls = 0
        self.value = {
            "protocol": HTTP_PROTOCOL,
            "epoch": "epoch-1",
            "chunk_tokens": 2,
            "max_prefill_tokens": 8,
            "commit_chunk_policy": "atomic",
        }

    def __call__(self):
        self.calls += 1
        return deepcopy(self.value)


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


@pytest.fixture
def tool_schema():
    return {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "count": {"type": "integer"},
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }


@pytest.fixture
def control():
    return FakeControl()


@pytest.fixture
def transport():
    return FakeTransport()


@pytest.fixture
def capability_source():
    return FakeCapabilities()


@pytest.fixture
def native_client(control, transport, capability_source):
    from sglang.srt.memory.client.native import NativeClient

    return NativeClient(
        "http://unused",
        transport=transport,
        control_transport=control,
        capabilities_transport=capability_source,
    )
