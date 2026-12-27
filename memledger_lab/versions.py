"""Version management for traces, plans and runs.

A run is reproducible only when it names the data it read and the plan it
executed.  This module owns those three things in one place:

* the trace manifest check (a replay never reads a file whose hash is stale);
* the plan/service record of one execution (``run.json``), which ties the
  parameters to the trace and tokenizer versions;
* the checksum helper both use.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_file(path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_trace(root, name):
    """Read a trace manifest and verify the file it describes."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    path = root / name
    if sha256_file(path) != manifest["hashes"][name]:
        raise ValueError(f"Trace checksum mismatch: {path}")
    return manifest


class RunRecord:
    """The ``run.json`` of one execution: parameters plus data versions.

    Written once when the run starts (incomplete), updated as the engine learns
    capabilities and the plan hash, and closed when the run ends.  A crash
    therefore leaves a readable record that is explicitly incomplete.
    """

    def __init__(self, path, parameters, manifest):
        self.path = Path(path)
        self.data = {
            "parameters": parameters,
            "hashes": manifest["hashes"],
            "tokenizer": manifest["tokenizer"],
            "dataset_revision": manifest["revision"],
            "complete": False,
        }

    def update(self, **fields):
        self.data.update(fields)

    def save(self):
        self.path.write_text(
            json.dumps(self.data, indent=2, default=str), encoding="utf8"
        )

    def close(self):
        self.data["complete"] = True
        self.save()
