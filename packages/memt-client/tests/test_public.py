import memt_client
from memt_client.chat_format import ChatFormat, load_chat_format
from memt_client.config import ClientConfig, SessionConfig
from memt_client.native import MemTClientError, NativeClient
from memt_client.parsers import ResponseParser
from memt_client.session import MemTSession


def test_public_exports():
    assert memt_client.__all__ == [
        "ChatFormat",
        "ClientConfig",
        "MemTClientError",
        "MemTSession",
        "NativeClient",
        "ResponseParser",
        "SessionConfig",
        "load_chat_format",
    ]
    assert memt_client.ChatFormat is ChatFormat
    assert memt_client.ClientConfig is ClientConfig
    assert memt_client.MemTClientError is MemTClientError
    assert memt_client.MemTSession is MemTSession
    assert memt_client.NativeClient is NativeClient
    assert memt_client.ResponseParser is ResponseParser
    assert memt_client.SessionConfig is SessionConfig
    assert memt_client.load_chat_format is load_chat_format
