"""Build the A/B/C sessions and compare their activations layer by layer.

The three sessions share one query suffix and differ only in committed memory:

* **A** commits memory A;
* **B** commits a different memory B;
* **C** is a read-only fork of A -- same memory, used without writing.

Everything is compared on the *query suffix* only. The memory prefix differs by
construction, so comparing whole sequences would report divergence at layer 0 for
a reason that has nothing to do with whether memory is read. The suffix is the
part a user's next token actually depends on.

Private memory here is represented as committed tokens, which is what the engine
can ingest without a pair of loaded checkpoints. That makes this a lower bound on
divergence: the served path also writes a memory matrix, which cannot reduce the
difference between two sessions' activations.
"""

from __future__ import annotations

import json
from pathlib import Path

from memledger_lab.characterization.layer_probe import (
    LayerProbe,
    analyze,
    divergence,
    summarize,
    write_report,
)

# The report's problem statement needs one query against three memories; eight
# tokens is enough to move the comparison out of the padding region and cheap
# enough to rerun per model.
QUERY_SUFFIX = 8


def sessions(shared, memory_a, memory_b):
    """Token sequences for A, B and the read-only fork C (memory first)."""
    shared = list(shared)
    memory_a = list(memory_a)
    memory_b = list(memory_b)
    if not shared:
        raise ValueError("shared suffix is empty")
    if not memory_a or not memory_b:
        raise ValueError("both memories must contribute at least one token")
    return {
        "A": memory_a + shared,
        "B": memory_b + shared,
        "C": memory_a + shared,
    }


def tail(states, tokens=QUERY_SUFFIX):
    """Keep the last ``tokens`` positions of every captured layer."""
    if tokens < 1:
        raise ValueError("tokens must be positive")
    result = []
    for tensor in states:
        if getattr(tensor, "dim", lambda: 0)() < 2:
            raise ValueError("captured tensors need a sequence dimension")
        result.append(tensor[..., -tokens:, :])
    return result


def load_model(model_dir, *, device="cuda", dtype="bfloat16"):
    """Load a checkpoint with its own modeling code and expose its layer list."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:  # pragma: no cover - depends on the node
        raise RuntimeError(
            "layer probing needs torch and transformers on the model node"
        ) from error
    torch_dtype = getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch_dtype, trust_remote_code=True
    ).to(device)
    model.eval()
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise RuntimeError(
            "model exposes no .model.layers; pass explicit modules instead"
        )
    return model, tokenizer, list(layers)


def run(model_dir, shared, memory_a, memory_b, *, device="cuda", query_tokens=QUERY_SUFFIX):
    """Capture A/B/C, compare, and return the report payload."""
    import torch

    model, tokenizer, layers = load_model(model_dir, device=device)
    probe = LayerProbe(layers)
    captures = {}
    for name, tokens in sessions(shared, memory_a, memory_b).items():
        ids = torch.tensor([tokens], device=device)
        with torch.no_grad():
            states = probe.capture(lambda: model(input_ids=ids, use_cache=False))
        captures[name] = tail(states, query_tokens)
    result = analyze(captures)
    return result, tokenizer


def probe_pair(captures, *, cosine_floor=0.999, l2_ceiling=1e-3):
    """Per-layer metrics for an already-captured pair (used by tests)."""
    metrics = divergence(captures["A"], captures["B"])
    return metrics


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--trace",
        default="/home/lxy/infra/1211/1211/dataset/traces/nano500",
        help="used only to draw a realistic shared prefix",
    )
    parser.add_argument("--memory-tokens", type=int, default=1024)
    parser.add_argument("--query-tokens", type=int, default=QUERY_SUFFIX)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/divergence.json")
    parser.add_argument("--plot", default=None)
    args = parser.parse_args(argv)

    shared, memory_a, memory_b = _inputs(args)
    result, _tokenizer = run(
        args.model,
        shared,
        memory_a,
        memory_b,
        device=args.device,
        query_tokens=args.query_tokens,
    )
    payload = write_report(result, args.out, model_dir=args.model)
    print(summarize(payload))
    if args.plot:
        from memledger_lab.characterization.plot_divergence import plot_report

        plot_report(args.out, args.plot)
        print(f"wrote {args.plot}")
    return payload


def _inputs(args):
    """Draw the three token sequences from the trace, or synthesise them."""
    path = Path(args.trace) / "corpus.jsonl"
    size = args.memory_tokens
    if path.exists():
        with path.open(encoding="utf8") as handle:
            row = json.loads(handle.readline())
        prompt = row["turns"][0]["prompt"]
        history = row["turns"][0]["history"]
        shared = history[-QUERY_SUFFIX:]
        memory_a = (prompt + history)[:size] or prompt[:size]
        memory_b = (history + prompt)[:size] or history[:size]
        if len(memory_a) < size or len(memory_b) < size:
            raise ValueError(
                f"trace row is too short for {size} memory tokens; lower --memory-tokens"
            )
        return shared, memory_a, memory_b
    base = list(range(1000, 1000 + size))
    return [1] * QUERY_SUFFIX, base, list(reversed(base))


if __name__ == "__main__":
    main()
