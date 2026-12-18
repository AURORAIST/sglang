import pytest

from sglang.srt.memory.client import ClientConfig, NativeClient, SessionConfig


def test_client_config_defaults():
    config = ClientConfig(base_url="http://host")
    assert config.api_key is None
    assert config.timeout == 300.0


def test_client_config_validation():
    with pytest.raises(ValueError):
        ClientConfig(base_url="")
    with pytest.raises(ValueError):
        ClientConfig(base_url="http://host", timeout=0)


def test_session_config_defaults():
    config = SessionConfig()
    assert config.enable_memory is False
    assert config.return_dict is False
    assert config.max_new_tokens == 512
    assert config.memory_read is None
    assert config.enable_thinking is None
    assert config.sampling == {}


def test_session_config_validation():
    with pytest.raises(ValueError):
        SessionConfig(enable_memory=1)
    with pytest.raises(ValueError):
        SessionConfig(max_new_tokens=-1)
    with pytest.raises(ValueError):
        SessionConfig(sampling=[])


def test_config_serialization_round_trip():
    config = SessionConfig(
        session="s",
        system_prompt="prompt",
        tools=[{"type": "function", "function": {"name": "lookup"}}],
        memory_read=False,
        enable_memory=True,
        enable_thinking=True,
        max_new_tokens=7,
        sampling={"temperature": 0},
        return_dict=True,
    )
    assert SessionConfig.from_dict(config.to_dict()) == config
    assert SessionConfig.from_json(config.to_json()) == config
    client = ClientConfig("http://h", api_key="k", timeout=12)
    assert ClientConfig.from_dict(client.to_dict()) == client
    assert ClientConfig.from_json(client.to_json()) == client


def test_from_dict_rejects_unknown_fields():
    with pytest.raises(ValueError, match="Unknown SessionConfig fields"):
        SessionConfig.from_dict({"nope": 1})
    with pytest.raises(ValueError, match="Unknown ClientConfig fields"):
        ClientConfig.from_dict({"base_url": "http://h", "nope": 1})


def test_native_client_uses_config(control, transport, capability_source):
    client = NativeClient(
        config={"base_url": "http://configured/", "api_key": "key", "timeout": 12},
        transport=transport,
        control_transport=control,
        capabilities_transport=capability_source,
    )
    assert client.base_url == "http://configured"
    assert client.api_key == "key"
    assert client.timeout == 12
    assert client.config.to_dict() == {
        "base_url": "http://configured",
        "api_key": "key",
        "timeout": 12,
    }


def test_native_client_explicit_arguments_override_config(
    control, transport, capability_source
):
    client = NativeClient(
        "http://explicit",
        config=ClientConfig("http://configured", api_key="key", timeout=12),
        api_key="other",
        timeout=30,
        transport=transport,
        control_transport=control,
        capabilities_transport=capability_source,
    )
    assert client.base_url == "http://explicit"
    assert client.api_key == "other"
    assert client.timeout == 30


def test_native_client_requires_base_url():
    with pytest.raises(ValueError, match="base_url"):
        NativeClient()
