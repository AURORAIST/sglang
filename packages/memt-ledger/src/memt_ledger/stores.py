"""Append-only event stores.

The ledger writes events through this interface, so storage is a deployment
choice rather than a code dependency.

``JsonlStore`` is the default durable backend: one JSON object per line, which
suits an append-only ledger and doubles as the exported dataset. ``SQLiteStore``
is optional and imports its driver lazily so the package still loads on systems
without a usable sqlite3 build.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod

from .events import LedgerEvent


class EventStore(ABC):
    """Minimal append-only store."""

    @abstractmethod
    def append(self, event: LedgerEvent) -> None:
        raise NotImplementedError

    @abstractmethod
    def iter_events(self, tenant_id=None):
        raise NotImplementedError

    def events(self, tenant_id=None):
        return list(self.iter_events(tenant_id))

    def count(self, tenant_id=None):
        return sum(1 for _ in self.iter_events(tenant_id))

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False


class MemoryStore(EventStore):
    """In-process store, useful for tests and short-lived runs."""

    def __init__(self):
        self._events = []

    def append(self, event):
        self._events.append(event)

    def iter_events(self, tenant_id=None):
        for event in list(self._events):
            if tenant_id is None or event.tenant_id == tenant_id:
                yield event


class JsonlStore(EventStore):
    """Durable append-only log: one JSON event per line."""

    def __init__(self, path):
        self.path = str(path)
        parent = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(parent, exist_ok=True)
        with open(self.path, "a", encoding="utf-8"):
            pass

    def append(self, event):
        line = json.dumps(event.to_dict(), sort_keys=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def iter_events(self, tenant_id=None):
        with open(self.path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                event = LedgerEvent.from_dict(json.loads(line))
                if tenant_id is None or event.tenant_id == tenant_id:
                    yield event


class SQLiteStore(EventStore):
    """Optional durable store backed by one table of JSON payloads."""

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS ledger_event (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL NOT NULL,
        tenant_id TEXT NOT NULL,
        partition_id TEXT NOT NULL,
        action TEXT NOT NULL,
        tier TEXT NOT NULL,
        payload TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_ledger_tenant ON ledger_event(tenant_id);
    CREATE INDEX IF NOT EXISTS idx_ledger_partition ON ledger_event(partition_id);
    """

    def __init__(self, path=":memory:"):
        try:
            import sqlite3
        except ImportError as error:  # pragma: no cover - depends on the host build
            raise ImportError(
                "SQLiteStore requires a working sqlite3 module; use JsonlStore instead"
            ) from error
        self.path = path
        self._connection = sqlite3.connect(path)
        self._connection.executescript(self._SCHEMA)
        self._connection.commit()

    def append(self, event):
        self._connection.execute(
            "INSERT INTO ledger_event (ts, tenant_id, partition_id, action, tier, payload)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                event.ts,
                event.tenant_id,
                event.partition_id,
                event.action,
                event.tier,
                json.dumps(event.to_dict(), sort_keys=True),
            ),
        )
        self._connection.commit()

    def iter_events(self, tenant_id=None):
        if tenant_id is None:
            rows = self._connection.execute(
                "SELECT payload FROM ledger_event ORDER BY ts, id"
            )
        else:
            rows = self._connection.execute(
                "SELECT payload FROM ledger_event WHERE tenant_id = ? ORDER BY ts, id",
                (tenant_id,),
            )
        for (payload,) in rows:
            yield LedgerEvent.from_dict(json.loads(payload))

    def close(self):
        self._connection.close()
