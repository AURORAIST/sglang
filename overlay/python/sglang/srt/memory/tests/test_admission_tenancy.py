"""HTTP identity: missing keys are 401, another tenant's session is 403."""

import asyncio
import json

from sglang.srt.memory.runtime.admission import MemoryRequestMiddleware
from sglang.srt.memory.runtime.tenancy import (
    KEYS_ENV,
    TenantDirectory,
    TenantMismatchError,
)


class _StubAdaptiveController:
    def start(self):
        return None


class StubService:
    """The middleware only needs identity and control."""

    def __init__(self, directory):
        self.directory = directory
        self.adaptive_budget = _StubAdaptiveController()
        self.adaptive_eviction = _StubAdaptiveController()

    def authenticate(self, authorization, tenant_key=None):
        return self.directory.identify(authorization, tenant_key)

    async def control(self, payload, tenant=None):
        if payload.get("action") != "create" and tenant != "acme":
            raise TenantMismatchError("Session belongs to another tenant")
        return {"action": payload.get("action"), "tenant": tenant}

    async def prepare(self, payload, tenant=None):
        raise AssertionError("prepare is not used by a control request")


async def _app(scope, receive, send):
    raise AssertionError("the wrapped app must not run for /memt/control")


def post(directory, body, headers=()):
    middleware = MemoryRequestMiddleware(_app, service=StubService(directory))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/memt/control",
        "headers": list(headers),
    }
    messages = [{"type": "http.request", "body": json.dumps(body).encode()}]
    sent = []

    async def receive():
        return messages.pop(0)

    async def send(message):
        sent.append(message)

    asyncio.run(middleware(scope, receive, send))
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    payload = b"".join(
        m.get("body", b"") for m in sent if m["type"] == "http.response.body"
    )
    return status, json.loads(payload or b"{}")


def test_missing_key_is_401_before_control_runs():
    directory = TenantDirectory.from_env({KEYS_ENV: "k1=acme"})
    status, _ = post(directory, {"action": "create", "session": "s1"})
    assert status == 401


def test_unknown_key_is_401():
    directory = TenantDirectory.from_env({KEYS_ENV: "k1=acme"})
    status, _ = post(
        directory,
        {"action": "create", "session": "s1"},
        headers=[(b"authorization", b"Bearer nope")],
    )
    assert status == 401


def test_a_key_travels_to_the_control_call():
    directory = TenantDirectory.from_env({KEYS_ENV: "k1=acme"})
    status, body = post(
        directory,
        {"action": "create", "session": "s1"},
        headers=[(b"authorization", b"Bearer k1")],
    )
    assert status == 200
    assert body["tenant"] == "acme"


def test_dedicated_header_carries_the_key_when_authorization_is_taken():
    directory = TenantDirectory.from_env({KEYS_ENV: "k1=acme"})
    status, body = post(
        directory,
        {"action": "create", "session": "s1"},
        headers=[
            (b"authorization", b"Bearer sglang-server-key"),
            (b"x-memt-tenant-key", b"k1"),
        ],
    )
    assert status == 200
    assert body["tenant"] == "acme"


def test_another_tenants_session_is_403():
    directory = TenantDirectory.from_env({KEYS_ENV: "k1=beta"})
    status, _ = post(
        directory,
        {"action": "publish", "session": "s1"},
        headers=[(b"authorization", b"Bearer k1")],
    )
    assert status == 403
