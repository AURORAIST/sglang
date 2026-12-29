"""Serializable configuration for the client.

ClientConfig covers the connection; SessionConfig covers session creation and
the per-turn generation defaults. Explicit call arguments always win over the
configuration, so a trace replayer or gateway can carry one config object and
override individual fields without rebuilding it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields

DEFAULT_HTTP_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_NEW_TOKENS = 512


class _Serializable:
    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError(f"{cls.__name__} requires a mapping")
        known = {item.name for item in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
        return cls(**values)

    def to_json(self):
        return json.dumps(self.to_dict())

    @classmethod
    def from_json(cls, payload):
        return cls.from_dict(json.loads(payload))


@dataclass
class ClientConfig(_Serializable):
    base_url: str
    api_key: str | None = None
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS

    def __post_init__(self):
        if not isinstance(self.base_url, str) or not self.base_url:
            raise ValueError("base_url must be a non-empty string")
        if not isinstance(self.timeout, (int, float)) or self.timeout <= 0:
            raise ValueError("timeout must be a positive number")


@dataclass
class SessionConfig(_Serializable):
    session: str | None = None
    system_prompt: str | None = None
    tools: list | None = None
    state: str | None = None
    memory_read: bool | None = None
    enable_memory: bool = False
    enable_thinking: bool | None = None
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    sampling: dict = field(default_factory=dict)
    return_dict: bool = False

    def __post_init__(self):
        if type(self.enable_memory) is not bool:
            raise ValueError("enable_memory must be a boolean")
        if type(self.return_dict) is not bool:
            raise ValueError("return_dict must be a boolean")
        if self.memory_read is not None and type(self.memory_read) is not bool:
            raise ValueError("memory_read must be a boolean or None")
        if self.enable_thinking is not None and type(self.enable_thinking) is not bool:
            raise ValueError("enable_thinking must be a boolean or None")
        if not isinstance(self.max_new_tokens, int) or self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        if not isinstance(self.sampling, dict):
            raise ValueError("sampling must be a dict")
        if self.tools is not None and not isinstance(self.tools, list):
            raise ValueError("tools must be a list of function schemas")



class Config:
    @staticmethod
    def client_config(value):
        if value is None or isinstance(value, ClientConfig):
            return value
        if isinstance(value, dict):
            return ClientConfig.from_dict(value)
        raise ValueError("config must be a ClientConfig or a mapping")

    @staticmethod
    def session_config(value):
        if value is None:
            return SessionConfig()
        if isinstance(value, SessionConfig):
            return value
        if isinstance(value, dict):
            return SessionConfig.from_dict(value)
        raise ValueError("config must be a SessionConfig or a mapping")

client_config = Config.client_config
session_config = Config.session_config



