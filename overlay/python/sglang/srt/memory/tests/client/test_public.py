import sglang.srt.memory.client as client
from sglang.srt.memory.client.chat_format import ChatFormat, load_chat_format
from sglang.srt.memory.client.config import ClientConfig, SessionConfig
from sglang.srt.memory.client.native import MemTClientError, NativeClient
from sglang.srt.memory.client.parsers import ResponseParser
from sglang.srt.memory.client.session import MemTSession


def test_public_exports():
    assert client.__all__ == [
        "ChatFormat",
        "ClientConfig",
        "MemTClientError",
        "MemTSession",
        "NativeClient",
        "ResponseParser",
        "SessionConfig",
        "load_chat_format",
    ]
    assert client.ChatFormat is ChatFormat
    assert client.ClientConfig is ClientConfig
    assert client.MemTClientError is MemTClientError
    assert client.MemTSession is MemTSession
    assert client.NativeClient is NativeClient
    assert client.ResponseParser is ResponseParser
    assert client.SessionConfig is SessionConfig
    assert client.load_chat_format is load_chat_format
