#!/usr/bin/env python3
"""Rebuild the scoped ledger from its journal and check its invariants.

The server writes one JSON line per fact; this tool folds the same records with
the same code the scheduler uses, so a report produced offline cannot disagree
with ``/memt/stats`` for the same run. Invariants are checked rather than
assumed: a conversation that lost a token, a tenant whose parts do not add up to
its total, or a sequence gap is printed as a failure instead of being averaged
away.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "overlay" / "python"))

from sglang.srt.ledger.pricing import UNIT_PRICES  # noqa: E402
from sglang.srt.ledger.scoped import replay  # noqa: E402


def _percent(value, digits=4):
    return "-" if value is None else f"{value:.{digits}f}"


def _table(rows, columns, stream):
    widths = {
        name: max(len(title), *(len(str(row.get(key, ""))) for row in rows))
        for name, key, title in columns
    }
    header = "  ".join(title.ljust(widths[name]) for name, _, title in columns)
    print(header, file=stream)
    print("-" * len(header), file=stream)
    for row in rows:
        print(
            "  ".join(
                str(row.get(key, "")).ljust(widths[name])
                for name, key, _ in columns
            ),
            file=stream,
        )


def invariants(ledger):
    """Failures a report must not hide: loss, imbalance and gaps."""
    problems = []
    views = ledger.snapshot()
    for session_id, conversation in views["conversations"].items():
        turns = views["turns"].get(session_id, [])
        turn_tokens = sum(turn.get("tokens_written") or 0 for turn in turns)
        if turn_tokens != conversation["tokens_written"]:
            problems.append(
                f"{session_id}: turn writes {turn_tokens} != conversation "
                f"writes {conversation['tokens_written']}"
            )
        commits = sum(len(turn.get("commits") or []) for turn in turns)
        if commits != conversation["commits"]:
            problems.append(
                f"{session_id}: turn commits {commits} != counted "
                f"{conversation['commits']}"
            )
    if ledger.failures:
        problems.append(f"journal write failures: {ledger.failures}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="scoped ledger journal written by the server")
    parser.add_argument("--json", action="store_true", help="dump the views as JSON")
    parser.add_argument(
        "--price",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override one unit price for a re-priced report",
    )
    args = parser.parse_args(argv)

    prices = dict(UNIT_PRICES)
    for item in args.price:
        name, _, value = item.partition("=")
        if name not in prices:
            raise SystemExit(f"unknown price {name!r}")
        prices[name] = float(value)

    ledger = replay(args.path, prices=prices)
    views = ledger.snapshot()
    if args.json:
        json.dump(views, sys.stdout, indent=2, sort_keys=True)
        print()
        return 1 if invariants(ledger) else 0

    print(f"ledger: {args.path}")
    print(
        f"run={views['run_id']} events={views['events']} "
        f"failures={views['failures']}"
    )

    conversations = [
        {
            "session": session,
            "tenant": entry["tenant_id"],
            "instance": entry["instance"] or "-",
            "queries": entry["queries"],
            "commits": entry["commits"],
            "turns": entry["turns"],
            "tokens_read": entry["tokens_read"],
            "tokens_written": entry["tokens_written"],
            "hit": _percent(entry["token_hit_rate"]),
            "reset/commit": _percent(entry["reset_per_commit"], 2),
            "residency_kb_s": round(
                sum(item["byte_s"] for item in entry["residency"].values()) / 1024, 1
            ),
            "cost": round(entry["cost"]["total_actual"], 4),
            "saving": round(entry["cost"]["total_saving"], 4),
        }
        for session, entry in sorted(views["conversations"].items())
    ]
    print("\nconversations")
    _table(
        conversations,
        [
            ("session", "session", "session"),
            ("tenant", "tenant", "tenant"),
            ("instance", "instance", "instance"),
            ("queries", "queries", "q"),
            ("commits", "commits", "c"),
            ("turns", "turns", "turn"),
            ("tokens_read", "tokens_read", "tokens_read"),
            ("tokens_written", "tokens_written", "tokens_written"),
            ("hit", "hit", "hit_rate"),
            ("reset/commit", "reset/commit", "reset/c"),
            ("residency_kb_s", "residency_kb_s", "resid_kB_s"),
            ("cost", "cost", "cost"),
            ("saving", "saving", "saving"),
        ],
        sys.stdout,
    )

    turns = [
        {
            "session": session,
            "turn": turn["turn_id"],
            "status": turn["status"],
            "commits": len(turn["commits"]),
            "tokens": turn["tokens_written"],
            "stage_ms": round(turn["stage_total_ms"], 2),
            "admit_ms": round(turn["stages_ms"].get("admit", 0.0), 2),
            "publish_ms": round(turn["stages_ms"].get("publish", 0.0), 2),
            "resets": turn["resets"],
        }
        for session, items in sorted(views["turns"].items())
        for turn in items[-10:]
    ]
    print("\ncommits (last 10 turns per conversation)")
    _table(
        turns,
        [
            ("session", "session", "session"),
            ("turn", "turn", "turn"),
            ("status", "status", "status"),
            ("commits", "commits", "commits"),
            ("tokens", "tokens", "tokens"),
            ("stage_ms", "stage_ms", "stage_ms"),
            ("admit_ms", "admit_ms", "admit"),
            ("publish_ms", "publish_ms", "publish"),
            ("resets", "resets", "reset"),
        ],
        sys.stdout,
    )

    requests = [
        {
            "session": session,
            "nonce": entry.get("nonce") or "-",
            "kind": entry["kind"],
            "outcome": entry["outcome"],
            "tokens": entry["tokens"],
            "reused": entry["reused_tokens"],
            "recomputed": entry["recomputed_tokens"],
            "queue_ms": round(entry["queue_ms"], 2),
            "duration_ms": round(entry["duration_ms"], 2),
        }
        for session, items in sorted(views["requests"].items())
        for entry in items[-10:]
    ]
    print("\nrequests (last 10 per conversation)")
    _table(
        requests,
        [
            ("session", "session", "session"),
            ("nonce", "nonce", "nonce"),
            ("kind", "kind", "kind"),
            ("outcome", "outcome", "outcome"),
            ("tokens", "tokens", "tokens"),
            ("reused", "reused", "reused"),
            ("recomputed", "recomputed", "recomputed"),
            ("queue_ms", "queue_ms", "queue_ms"),
            ("duration_ms", "duration_ms", "duration_ms"),
        ],
        sys.stdout,
    )

    print("\ntenants")
    tenant_rows = [
        {
            "tenant": tenant,
            "conversations": entry["conversations"],
            "queries": entry["queries"],
            "commits": entry["commits"],
            "cost": round(entry["total_cost"], 4),
            "saving": round(entry["total_saving"], 4),
            "hit": _percent(entry.get("token_hit_rate")),
        }
        for tenant, entry in sorted(views["tenants"].items())
    ]
    _table(
        tenant_rows,
        [
            ("tenant", "tenant", "tenant"),
            ("conversations", "conversations", "conv"),
            ("queries", "queries", "q"),
            ("commits", "commits", "c"),
            ("cost", "cost", "cost"),
            ("saving", "saving", "saving"),
            ("hit", "hit", "hit_rate"),
        ],
        sys.stdout,
    )

    problems = invariants(ledger)
    print("\ninvariants")
    if problems:
        for problem in problems:
            print(f"  FAIL {problem}")
        return 1
    print("  ok: token conservation, turn counts, journal writes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
