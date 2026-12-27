"""Build portable token traces from mixed WildChat, UltraChat, and Glaive datasets."""

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

# Run as a script or as ``dataset.mixed``: the lab root is the package parent.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset.registry import DATASETS, DATASET_ROOT, files_for, path_for

MODEL_DIR = Path("/home/lxy/infra/1211/models/MemT-1.0-Nano")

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

def sample_wildchat(files, rng, count, min_turns):
    groups = []
    for path in files:
        groups.extend((path, i) for i in range(pq.ParquetFile(path).num_row_groups))
    rng.shuffle(groups)
    columns = ["conversation.list.element.content", "conversation.list.element.role", "conversation.list.element.turn_identifier"]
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
            if any(m["role"] != ("user", "assistant")[i % 2] or not (m["content"] or "").strip() for i, m in enumerate(messages)):
                continue
            seen.add(identifier)
            yield identifier, messages
            if len(seen) >= count:
                return

def sample_ultrachat(files, rng, count, min_turns):
    rng.shuffle(files)
    seen = set()
    for path in files:
        table = pq.read_table(path, columns=["messages"])
        rows = table.to_pylist()
        rng.shuffle(rows)
        for row in rows:
            messages = row["messages"]
            if not messages or len(messages) < min_turns * 2 or len(messages) % 2:
                continue
            identifier = hashlib.md5(messages[0]["content"].encode()).hexdigest()
            if identifier in seen:
                continue
            if any(m["role"] != ("user", "assistant")[i % 2] or not (m["content"] or "").strip() for i, m in enumerate(messages)):
                continue
            seen.add(identifier)
            yield identifier, messages
            if len(seen) >= count:
                return

def sample_glaive_robust(path, rng, count, min_turns):
    with open(path, 'r') as f:
        data = json.load(f)
    rng.shuffle(data)
    seen = set()
    for row in data:
        chat_str = row.get("chat", "")
        if not chat_str: continue
        parts = chat_str.split("\n\n\n")
        formatted = []
        for p in parts:
            p = p.strip()
            if p.startswith("USER:"):
                formatted.append({"role": "user", "content": p[len("USER:"):].strip()})
            elif p.startswith("ASSISTANT:"):
                content = p[len("ASSISTANT:"):].strip()
                if "<|endoftext|>" in content:
                    content = content.split("<|endoftext|>")[0].strip()
                formatted.append({"role": "assistant", "content": content})
        if len(formatted) < min_turns * 2: continue
        if len(formatted) % 2 != 0: formatted = formatted[:-1]
        if len(formatted) < min_turns * 2: continue
        identifier = hashlib.md5(formatted[0]["content"].encode()).hexdigest()
        if identifier in seen: continue
        seen.add(identifier)
        yield identifier, formatted
        if len(seen) >= count: return

def process_corpus(args, rows_gen, nano, name):
    buckets = defaultdict(list)
    count = 0
    for identifier, messages in rows_gen:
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
            {"id": f"{name}-{identifier}", "turns": turns, "tokens": tokens, "bucket": bucket, "source": name}
        )
        count += 1
        if count >= args.count_per_dataset:
            break
    
    selected = []
    while len(selected) < args.count_per_dataset:
        available = [k for k, rows in buckets.items() if rows]
        if not available: break
        random.shuffle(available)
        for key in available:
            selected.append(buckets[key].pop())
            if len(selected) == args.count_per_dataset: break
    return selected

def quality_cases(rows, nano, count, seed):
    rng = random.Random(seed)
    for i in range(count):
        row = rows[i % len(rows)]
        history = [t["history"] for t in row["turns"]]
        codes = rng.sample(range(100000, 1000000), 3)
        first, second, third = map(str, codes)
        question = "What is the current code for locker A? Reply with just the six digits."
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
    parser = argparse.ArgumentParser()
    # Paths default to the shared registry; override only for one-off layouts.
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--wildchat", type=Path, default=None)
    parser.add_argument("--ultrachat", type=Path, default=None)
    parser.add_argument("--glaive", type=Path, default=None)
    parser.add_argument("--model", type=Path, default=MODEL_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--count-per-dataset", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1211)
    parser.add_argument("--min-turns", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-turn-tokens", type=int, default=8192)
    parser.add_argument("--cases", type=int, default=160)
    args = parser.parse_args()
    args.wildchat = args.wildchat or path_for("wildchat", args.dataset_root)
    args.ultrachat = args.ultrachat or path_for("ultrachat", args.dataset_root)
    args.glaive = args.glaive or path_for("glaive", args.dataset_root)
    args.out = args.out or args.dataset_root / (
        f"mixed_trace_{args.count_per_dataset * len(DATASETS) // 1000}k"
    )

    rng = random.Random(args.seed)
    nano = Nano(args.model)
    all_rows = []
    
    print("Processing WildChat...")
    wc_files = files_for("wildchat", args.dataset_root)
    wc_rows = process_corpus(args, sample_wildchat(wc_files, rng, args.count_per_dataset * 2, args.min_turns), nano, "wildchat")
    all_rows.extend(wc_rows)
    
    print("Processing UltraChat...")
    uc_files = files_for("ultrachat", args.dataset_root)
    uc_rows = process_corpus(args, sample_ultrachat(uc_files, rng, args.count_per_dataset * 2, args.min_turns), nano, "ultrachat")
    all_rows.extend(uc_rows)
    
    print("Processing Glaive...")
    glaive_path = args.glaive / DATASETS["glaive"]["glob"]
    g_rows = process_corpus(args, sample_glaive_robust(glaive_path, rng, args.count_per_dataset * 2, args.min_turns), nano, "glaive")
    all_rows.extend(g_rows)
    
    rng.shuffle(all_rows)
    args.out.mkdir(parents=True, exist_ok=True)
    
    write_rows(args.out / "corpus.jsonl", all_rows)
    write_rows(args.out / "quality.jsonl", quality_cases(all_rows, nano, args.cases, args.seed))
    
    probe = {
        "query": nano.encode("What is my personal code? Reply only with six digits."),
        "facts": {
            code: nano.encode("My personal code is " + code + ".", "Understood.")
            for code in ("518274", "936105", "267431")
        },
    }
    write_rows(args.out / "probe.json", [probe])
            
    total = args.count_per_dataset * len(DATASETS)
    manifest = {
        "dataset": f"mixed-{total // 1000}k" if total >= 1000 else f"mixed-{total}",
        "revision": None,
        "sources": [DATASETS[name]["label"] for name in ("wildchat", "ultrachat", "glaive")],
        "count": len(all_rows),
        "parameters": {
            "count": len(all_rows),
            "count_per_dataset": args.count_per_dataset,
            "seed": args.seed,
            "min_turns": args.min_turns,
            "max_turns": args.max_turns,
            "max_turn_tokens": args.max_turn_tokens,
            "cases": args.cases,
        },
        "turn_end": nano.tokens.encode("<|im_end|>\n", add_special_tokens=False).ids,
        "tokens": sum(r["tokens"] for r in all_rows),
        "buckets": Counter(r["bucket"] for r in all_rows),
        "source_counts": Counter(r["source"] for r in all_rows),
        "tokenizer": nano.files,
        "hashes": {
            name: digest(args.out / name)
            for name in ("corpus.jsonl", "quality.jsonl", "probe.json")
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Finished! Total {len(all_rows)} samples in {args.out}")

if __name__ == "__main__":
    main()
