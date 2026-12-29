"""Resolve which tenant a MemT request belongs to, and only from its credential.

A tenant name that the client writes into the payload is a claim, not an
identity: any caller could claim another tenant, spend its quota and pollute its
ledger. Once a key map is configured every request must present a key, and the
tenant it maps to is the only tenant the request can touch; the payload's
``tenant_id`` may confirm that name but never replace it.

Without a key map the server keeps the single-tenant research behaviour: the
create payload names the tenant. That mode is explicit in ``/memt/capabilities``
so a deployment cannot mistake one for the other.
"""

from __future__ import annotations

import json
import os

from sglang.srt.memory.protocol import SessionError

KEYS_ENV = "MEMT_TENANT_KEYS"
KEYS_PATH_ENV = "MEMT_TENANT_KEYS_PATH"

DISABLED = "disabled"
REQUIRED = "required"


class TenantAuthError(SessionError):
    """The request carried no credential, or one no tenant owns."""


class TenantMismatchError(SessionError):
    """The request addressed a tenant or session it does not own."""


class TenantDirectory:
    """A key -> tenant map. Empty means identity is not enforced."""

    def __init__(self, keys=None, mode=None):
        self._keys = dict(keys or {})
        for key, tenant in self._keys.items():
            if not isinstance(key, str) or not key:
                raise ValueError("Tenant key must be a non-empty string")
            if not isinstance(tenant, str) or not tenant:
                raise ValueError("Tenant name must be a non-empty string")
        self.mode = mode or (REQUIRED if self._keys else DISABLED)

    @property
    def enforced(self):
        return bool(self._keys)

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        inline = env.get(KEYS_ENV)
        path = env.get(KEYS_PATH_ENV)
        if inline and path:
            raise ValueError(f"Set only one of {KEYS_ENV} and {KEYS_PATH_ENV}")
        if inline:
            return cls(_parse_inline(inline))
        if path:
            return cls(_parse_file(path))
        return cls()

    def identify(self, authorization=None, tenant_key=None):
        """Return the tenant proven by the request's credential.

        ``x-memt-tenant-key`` exists because ``Authorization`` may already be
        consumed by SGLang's own ``--api-key``: one header cannot carry two
        independent credentials. Either header is enough; when both are present
        the dedicated one wins.
        """
        if not self.enforced:
            return None
        key = tenant_key.strip() if isinstance(tenant_key, str) else ""
        if not key:
            if not isinstance(authorization, str) or not authorization.strip():
                raise TenantAuthError("A tenant API key is required")
            scheme, _, key = authorization.strip().partition(" ")
            if scheme.lower() != "bearer" or not key.strip():
                raise TenantAuthError("Authorization must be 'Bearer <api key>'")
            key = key.strip()
        tenant = self._keys.get(key)
        if tenant is None:
            # The key itself is never echoed: a rejected credential must not end
            # up in logs or in an error response.
            raise TenantAuthError("Unknown tenant API key")
        return tenant

    def resolve(self, authenticated, claimed=None):
        """Pick the tenant to bind, rejecting a conflicting payload claim."""
        if self.enforced:
            if claimed is not None and claimed != authenticated:
                raise TenantMismatchError(
                    "tenant_id in the payload does not match the API key"
                )
            return authenticated
        if claimed is None:
            return "default"
        if not isinstance(claimed, str) or not claimed:
            raise ValueError("tenant_id must be a non-empty string")
        return claimed



class Tenancy:
    @staticmethod
    def _parse_inline(value):
        keys = {}
        for item in value.split(","):
            item = item.strip()
            if not item:
                continue
            key, separator, tenant = item.partition("=")
            key, tenant = key.strip(), tenant.strip()
            if not separator or not key or not tenant:
                raise ValueError(
                    f"{KEYS_ENV} entries must look like key=tenant, got {item!r}"
                )
            if keys.get(key, tenant) != tenant:
                raise ValueError(f"Tenant key {key!r} is mapped to two tenants")
            keys[key] = tenant
        if not keys:
            raise ValueError(f"{KEYS_ENV} is set but names no key")
        return keys

    @staticmethod
    def _parse_file(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot read {KEYS_PATH_ENV} at {path}: {error}") from error
        if not isinstance(payload, dict) or not payload:
            raise ValueError(f"{KEYS_PATH_ENV} must contain a non-empty JSON object")
        return payload

    @staticmethod
    def ensure_owner(owner, authenticated, enforced):
        """Fail when a request touches a session that belongs to another tenant.

        ``authenticated`` is ``None`` only for trusted in-process callers (the
        optimizer, tests); every HTTP path resolves a tenant first.
        """
        if enforced and authenticated is not None and authenticated != owner:
            raise TenantMismatchError("Session belongs to another tenant")

_parse_file = Tenancy._parse_file
_parse_inline = Tenancy._parse_inline
ensure_owner = Tenancy.ensure_owner





