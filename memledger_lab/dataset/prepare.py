"""Build portable token traces from a local WildChat-1M snapshot."""

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Nano:
    def __init__(self, model):
        self.tokens = Tokenizer.from_file(str(model / "tokenizer.json"))
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        self.chat = env.from_string(
            (model / "chat_template.jinja").read_text(encoding="utf8")
        )
        self.files = {
            f: digest(model / f) for f in ("tokenizer.json", "chat_template.jinja")
        }

    def encode(self, question, answer=None, system=None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": question})
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
        rendered = self.chat.render(
            messages=messages,
            tools=None,
            add_generation_prompt=answer is None,
            enable_thinking=False,
            preserve_thinking=True,
        )
        return self.tokens.encode(rendered, add_special_tokens=False).ids


def sample_rows(files, rng, candidates, min_turns):
    # Shuffle row groups across shards, then rows within each group. Read no IP/header fields.
    groups = []
    for path in files:
        groups.extend((path, i) for i in range(pq.ParquetFile(path).num_row_groups))
    rng.shuffle(groups)
    columns = [
        "conversation.list.element." + key
        for key in ("content", "role", "turn_identifier")
    ]
    seen = set()
    for path, index in groups:
        rows = pq.ParquetFile(path).read_row_group(index, columns=columns).to_pylist()
        rng.shuffle(rows)
        for row in rows:
            messages = row["conversation"]
            if not messages or len(messages) < min_turns * 2 or len(messages) % 2:
                continue
            identifier = messages[0]["turn_identifier"]
            if identifier is None or identifier in seen:
                continue
            if any(
                m["role"] != ("user", "assistant")[i % 2]
                or not (m["content"] or "").strip()
                for i, m in enumerate(messages)
            ):
                continue
            seen.add(identifier)
            yield identifier, messages
            if len(seen) >= candidates:
                return


def corpus(args, files, nano):
    rng = random.Random(args.seed)
    buckets = defaultdict(list)
    for identifier, messages in sample_rows(files, rng, args.count * 3, args.min_turns):
        turns = []
        for i in range(0, min(len(messages), 2 * args.max_turns), 2):
            question, answer = messages[i]["content"], messages[i + 1]["content"]
            prompt = nano.encode(question)
            history = nano.encode(question, answer)
            if max(len(prompt), len(history)) > args.max_turn_tokens:
                break
            turns.append({"prompt": prompt, "history": history})
        if len(turns) < args.min_turns:
            continue
        tokens = sum(len(t["history"]) for t in turns)
        bucket = "short" if tokens < 2048 else "medium" if tokens < 8192 else "long"
        bucket += "-multi" if len(turns) < 6 else "-deep"
        buckets[bucket].append(
            {"id": str(identifier), "turns": turns, "tokens": tokens, "bucket": bucket}
        )
    selected = []
    while len(selected) < args.count:
        available = [k for k, rows in buckets.items() if rows]
        if not available:
            raise ValueError(
                f"Only {len(selected)} usable samples. Reduce count or relax filters."
            )
        rng.shuffle(available)
        for key in available:
            selected.append(buckets[key].pop())
            if len(selected) == args.count:
                break
    rng.shuffle(selected)
    return selected


def quality_cases(rows, nano, count, seed):
    rng = random.Random(seed)
    for i in range(count):
        row = rows[i % len(rows)]
        history = [t["history"] for t in row["turns"]]
        codes = rng.sample(range(100000, 1000000), 3)
        first, second, third = map(str, codes)
        question = (
            "What is the current code for locker A? Reply with just the six digits."
        )
        system = None
        fact = f"The code for locker A is {first}."
        expected = [first]
        if i % 4 < 2:
            category = "multi_needle"
            update = f"The code for locker B is {second}."
            question = "Give the codes for lockers A and B in that order, digits only, separated by a space."
            expected.append(second)
        elif i % 4 == 2:
            category = "overwrite"
            update = f"Replace the old code for locker A with {third}."
            expected = [third]
        else:
            category = "system_prefix"
            system = "You manage locker codes. Retain the latest assigned value for each locker."
            update = f"The code for locker B is {second}."
        segments = [
            nano.encode(fact, "Understood.", system),
            *history[: len(history) // 2],
            nano.encode(update, "Understood.", system),
            *history[len(history) // 2 :],
        ]
        yield {
            "case": i,
            "category": category,
            "source": row["id"],
            "segments": segments,
            "query": nano.encode(question, system=system),
            "expected": expected,
        }


def write_rows(path, rows):
    with path.open("w", encoding="utf8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=os.getenv("WILDCHAT_DIR") or "/home/lxy/infra/1211/dataset/WildChat-1M",
        help="Local WildChat-1M Parquet directory (default: %(default)s)",
    )
    parser.add_argument(
        "--model", type=Path, required=True, help="Nano tokenizer directory"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1211)
    parser.add_argument("--min-turns", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-turn-tokens", type=int, default=8192)
    parser.add_argument("--cases", type=int, default=160)
    args = parser.parse_args()
    if (
        not 1 <= args.min_turns <= args.max_turns
        or min(args.count, args.cases, args.max_turn_tokens) < 1
    ):
        parser.error("Invalid sample size or turn limits")
    args.data = args.data.expanduser()
    if not args.data.is_dir():
        parser.error(
            f"Missing dataset directory {args.data}. Set --data or WILDCHAT_DIR."
        )
    files = sorted(args.data.rglob("*.parquet"))
    if not files:
        parser.error(f"No WildChat Parquet files found under {args.data}")
    print(f"Reading {len(files)} Parquet shards from {args.data}", flush=True)
    if args.out.exists():
        parser.error("Choose a new output directory")
    nano = Nano(args.model)
    rows = corpus(args, files, nano)
    args.out.mkdir(parents=True)
    write_rows(args.out / "corpus.jsonl", rows)
    write_rows(
        args.out / "quality.jsonl", quality_cases(rows, nano, args.cases, args.seed)
    )
    probe = {
        "query": nano.encode("What is my personal code? Reply only with six digits."),
        "facts": {
            code: nano.encode("My personal code is " + code + ".", "Understood.")
            for code in ("518274", "936105", "267431")
        },
    }
    write_rows(args.out / "probe.json", [probe])
    metadata = (
        args.data / ".cache/huggingface/download/data" / (files[0].name + ".metadata")
    )
    manifest = {
        "dataset": "allenai/WildChat-1M",
        "revision": metadata.read_text().splitlines()[0] if metadata.exists() else None,
        "shards": [p.name for p in files],
        "tokenizer": nano.files,
        "parameters": {k: v for k, v in vars(args).items() if not isinstance(v, Path)},
        "turn_end": nano.tokens.encode("<|im_end|>\n", add_special_tokens=False).ids,
        "buckets": Counter(r["bucket"] for r in rows),
        "tokens": sum(r["tokens"] for r in rows),
        "hashes": {
            name: digest(args.out / name)
            for name in ("corpus.jsonl", "quality.jsonl", "probe.json")
        },
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf8"
    )
    print(
        f"Prepared {len(rows)} conversations, {manifest['tokens']} history tokens in {args.out}"
    )


if __name__ == "__main__":
    main()
