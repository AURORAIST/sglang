from contextlib import contextmanager
from copy import deepcopy

from sglang.srt.memory.client.chat_format import ChatFormat
from sglang.srt.memory.client.config import SessionConfig
from sglang.srt.memory.client.parsers import QwenResponseParser
from sglang.srt.memory.client.session import MemTSession


class FakeSessionClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.queries = []
        self.commits = []
        self.controls = []
        self.transactions = []
        self.created = None

    def capabilities(self, *, refresh=False):
        return {"epoch": "epoch-1", "snapshot_identity": "test-identity"}

    def create_session(self, session, **kwargs):
        self.created = (session, kwargs)
        return session or "session"

    @contextmanager
    def lease(self, session):
        yield "lease"

    @contextmanager
    def transaction(self, session, *, lease, memory_read=None):
        self.transactions.append({"memory_read": memory_read})
        yield "transaction"

    def query(self, session, ids, **kwargs):
        self.queries.append((tuple(ids), deepcopy(kwargs)))
        return deepcopy(next(self.responses))

    def commit_turns(self, session, turns, **kwargs):
        self.commits.append((deepcopy(turns), deepcopy(kwargs)))

    def has_unreleased_lease(self, session):
        return False

    def control(self, session, action, **kwargs):
        self.controls.append({"action": action, **deepcopy(kwargs)})
        if action == "export":
            return {"snapshot_id": "snapshot-1"}
        if action == "import":
            return {"has_memory": True}
        raise AssertionError(f"Unexpected control action: {action}")


class RecordingChatFormat(ChatFormat):
    encoding = "qwen-text-raw-v1"

    @property
    def identity(self):
        return "test-identity"

    def __init__(self, tokenizer):
        super().__init__(tokenizer, chat_template_kwargs={}, model_config={})
        self.replay_states = []
        self.query_messages = []

    def replay(self, ids, *, has_memory):
        self.replay_states.append(has_memory)
        return super().replay(ids, has_memory=has_memory)

    def query(self, turns, **kwargs):
        self.query_messages.append(
            deepcopy([message for turn in turns for message in turn.messages])
        )
        return super().query(turns, **kwargs)


def completion(tokenizer, content):
    return {
        "output_ids": [tokenizer.token(content), tokenizer.eos_token_id],
        "meta_info": {"finish_reason": {"type": "stop"}},
    }


def make_session(tokenizer, responses, tools=None):
    client = FakeSessionClient(responses)
    chat_format = RecordingChatFormat(tokenizer)
    session = MemTSession(
        client,
        chat_format,
        QwenResponseParser(tokenizer),
        session="session",
        tools=tools,
    )
    return session, client, chat_format


def test_chat_auto_commits_all_completed_turns(tokenizer):
    session, client, chat_format = make_session(
        tokenizer,
        [completion(tokenizer, "first answer"), completion(tokenizer, "second answer")],
    )
    assert client.created == (
        "session",
        {"memory_read": True, "epoch": "epoch-1"},
    )

    assert session.chat("first") == "first answer"
    assert len(session.messages) == 2
    result = session.chat("second", enable_memory=True, return_dict=True)

    assert result["answer"] == "second answer"
    assert result["memory_updated"] is True
    assert result["committed_turns"] == 2
    assert len(client.commits) == 1
    assert len(client.commits[0][0]) == 2
    assert chat_format.replay_states == [False, True]
    assert session.messages == []


def test_tool_results_continue_and_complete_pending_turn(tokenizer, tool_schema):
    tool_request = (
        "<tool_call>\n<function=lookup>\n"
        "<parameter=city>Paris</parameter>\n"
        "</function>\n</tool_call>"
    )
    session, client, chat_format = make_session(
        tokenizer,
        [completion(tokenizer, tool_request), completion(tokenizer, "It is sunny")],
        tools=[tool_schema],
    )

    pending = session.chat("weather?", enable_memory=True)
    assert pending["requires_action"] is True
    assert pending["finish_reason"] == "tool_calls"
    assert client.commits == []
    call_id = pending["tool_calls"][0]["id"]

    result = session.submit_tool_results(
        [{"tool_call_id": call_id, "content": "sunny"}]
    )

    assert result["answer"] == "It is sunny"
    assert result["requires_action"] is False
    assert result["memory_updated"] is True
    assert result["committed_turns"] == 1
    assert chat_format.query_messages[1][-1] == {
        "role": "tool",
        "tool_call_id": call_id,
        "content": "sunny",
    }
    assert len(client.commits) == 1
    assert len(client.commits[0][0]) == 1
    assert session.messages == []


def test_snapshot_export_and_import_stay_inside_transactions(tokenizer):
    session, client, _ = make_session(tokenizer, [])

    assert session.save_state(overwrite=True) == {
        "path": "snapshot-1",
        "publication": "published",
    }
    assert session.load_state("snapshot-1") == {"has_memory": True}

    assert client.transactions == [{"memory_read": None}, {"memory_read": True}]
    assert [call["action"] for call in client.controls] == ["export", "import"]
    export, restore = client.controls
    assert export["lease"] == restore["lease"] == "lease"
    assert export["transaction"] == restore["transaction"] == "transaction"
    assert export["file"] is None
    assert export["encoding"] == restore["encoding"] == "qwen-text-raw-v1"
    assert export["overwrite"] is True
    assert restore["file"] == "snapshot-1"
    assert session.memory_read is True


def test_session_config_defaults_apply(tokenizer):
    client = FakeSessionClient([completion(tokenizer, "answer")])
    config = SessionConfig(
        session="session", enable_memory=True, max_new_tokens=7, return_dict=True
    )
    session = MemTSession(
        client,
        RecordingChatFormat(tokenizer),
        QwenResponseParser(tokenizer),
        config=config,
    )
    assert client.created == ("session", {"memory_read": True, "epoch": "epoch-1"})
    result = session.chat("question")
    assert result["answer"] == "answer"
    assert result["memory_updated"] is True
    assert client.queries[0][1]["max_new_tokens"] == 7


def test_session_config_memory_read_and_explicit_override(tokenizer):
    client = FakeSessionClient([])
    config = SessionConfig(
        session="cfg", system_prompt="cfg-prompt", memory_read=False
    )
    session = MemTSession(
        client,
        RecordingChatFormat(tokenizer),
        QwenResponseParser(tokenizer),
        config=config,
        session="explicit",
        system_prompt="explicit-prompt",
    )
    assert client.created == ("explicit", {"memory_read": False, "epoch": "epoch-1"})
    assert session.system_prompt == "explicit-prompt"
