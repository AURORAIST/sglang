"""Tenant identity: a key proves the tenant, a payload only confirms it."""

import json

import pytest

from sglang.srt.memory.protocol import SessionError
from sglang.srt.memory.runtime.tenancy import (
    KEYS_ENV,
    KEYS_PATH_ENV,
    TenantAuthError,
    TenantDirectory,
    TenantMismatchError,
    ensure_owner,
)


def test_unenforced_mode_keeps_the_payload_tenant():
    directory = TenantDirectory()
    assert directory.mode == "disabled"
    assert directory.enforced is False
    assert directory.identify(None) is None
    assert directory.resolve(None, "acme") == "acme"
    assert directory.resolve(None, None) == "default"


def test_unenforced_mode_still_rejects_an_empty_tenant():
    with pytest.raises(ValueError):
        TenantDirectory().resolve(None, "")


def test_inline_keys_name_the_tenant():
    directory = TenantDirectory.from_env({KEYS_ENV: "k1=acme, k2=beta"})
    assert directory.enforced is True
    assert directory.identify("Bearer k1") == "acme"
    assert directory.identify("bearer k2") == "beta"


def test_missing_or_unknown_key_is_an_auth_error():
    directory = TenantDirectory.from_env({KEYS_ENV: "k1=acme"})
    for header in (None, "", "Basic k1", "Bearer", "Bearer nope"):
        with pytest.raises(TenantAuthError):
            directory.identify(header)


def test_a_rejected_key_is_never_echoed():
    directory = TenantDirectory.from_env({KEYS_ENV: "k1=acme"})
    try:
        directory.identify("Bearer super-secret")
    except TenantAuthError as error:
        assert "super-secret" not in str(error)


def test_payload_claim_must_match_the_key():
    directory = TenantDirectory.from_env({KEYS_ENV: "k1=acme"})
    assert directory.resolve("acme", "acme") == "acme"
    assert directory.resolve("acme", None) == "acme"
    with pytest.raises(TenantMismatchError):
        directory.resolve("acme", "beta")


def test_key_file_mapping(tmp_path):
    path = tmp_path / "tenants.json"
    path.write_text(json.dumps({"k1": "acme"}), encoding="utf8")
    directory = TenantDirectory.from_env({KEYS_PATH_ENV: str(path)})
    assert directory.identify("Bearer k1") == "acme"


def test_malformed_key_sources_fail_at_startup(tmp_path):
    with pytest.raises(ValueError):
        TenantDirectory.from_env({KEYS_ENV: "k1=acme", KEYS_PATH_ENV: "x"})
    with pytest.raises(ValueError):
        TenantDirectory.from_env({KEYS_ENV: "no-separator"})
    with pytest.raises(ValueError):
        TenantDirectory.from_env({KEYS_ENV: ","})
    with pytest.raises(ValueError):
        TenantDirectory.from_env({KEYS_ENV: "k1=acme,k1=beta"})
    with pytest.raises(ValueError):
        TenantDirectory.from_env({KEYS_PATH_ENV: str(tmp_path / "missing.json")})
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError):
        TenantDirectory.from_env({KEYS_PATH_ENV: str(empty)})


def test_ownership_is_enforced_only_when_configured():
    ensure_owner("acme", "acme", True)
    ensure_owner("acme", None, True)  # trusted in-process caller
    ensure_owner("acme", "beta", False)  # identity not enforced
    with pytest.raises(TenantMismatchError):
        ensure_owner("acme", "beta", True)


def test_identity_errors_are_session_errors():
    # The HTTP layer catches SessionError when preparing a request; identity
    # failures have to travel the same path to reach the status mapping.
    assert issubclass(TenantAuthError, SessionError)
    assert issubclass(TenantMismatchError, SessionError)
