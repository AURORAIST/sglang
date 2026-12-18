"""Load a prepared WildChat trace without importing the serving stack.

The trace is the only external input the simulator trusts, so it is verified
against the manifest checksum before a single event is generated. A stale corpus
would otherwise show up as a plausible-but-wrong latency curve, which is worse
than a failed run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Turn:
    prompt_tokens: int
    history_tokens: int

    @property
    def context_tokens(self):
        """What a query at this turn reads: prompt plus the history it joins."""
        return self.prompt_tokens + self.history_tokens


@dataclass(frozen=True)
class Conversation:
    id: str
    bucket: str
    turns: tuple[Turn, ...]
    tokens: int


@dataclass(frozen=True)
class Trace:
    root: Path
    manifest: dict
    conversations: tuple[Conversation, ...]

    @property
    def tokens(self):
        return sum(conversation.tokens for conversation in self.conversations)

    def __len__(self):
        return len(self.conversations)


def _checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_trace(root, *, verify=True):
    """Read ``corpus.jsonl`` and its manifest.

    ``verify=False`` exists for edited copies used in tests; a real experiment
    should always leave it on.
    """
    root = Path(root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    if verify:
        expected = manifest.get("hashes", {}).get("corpus.jsonl")
        if expected is None:
            raise ValueError(f"{manifest_path} records no corpus checksum")
        actual = _checksum(root / "corpus.jsonl")
        if actual != expected:
            raise ValueError(
                f"Trace checksum mismatch in {root}: {actual} != {expected}"
            )
    conversations = []
    with (root / "corpus.jsonl").open(encoding="utf8") as handle:
        for line in handle:
            row = json.loads(line)
            turns = tuple(
                Turn(
                    prompt_tokens=len(turn["prompt"]),
                    history_tokens=len(turn["history"]),
                )
                for turn in row["turns"]
            )
            conversations.append(
                Conversation(
                    id=str(row["id"]),
                    bucket=row.get("bucket", "unknown"),
                    turns=turns,
                    tokens=sum(turn.context_tokens for turn in turns),
                )
            )
    if not conversations:
        raise ValueError(f"{root / 'corpus.jsonl'} holds no conversations")
    return Trace(root=root, manifest=manifest, conversations=tuple(conversations))
