"""The expensive half: does private memory change the hidden state at all?

If two sessions with different memory produce the same activations through all
40 layers, cross-tenant KV sharing would be safe and the whole isolation argument
would collapse. The probe answers that directly: same input tokens, different
memory state, compare every layer's output.

The comparison is done on captured tensors, not on logits, because the point is
to find *where* divergence starts -- an early layer means the memory is read
almost immediately (so KV from layer 0 upward cannot be shared), a late layer
means the opposite. Both are useful; guessing is not.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

from memledger_lab.calibration.geometry import from_config


@dataclass(frozen=True)
class LayerMetric:
    layer: int
    relative_l2: float
    cosine: float
    max_abs: float

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Divergence:
    pairs: dict
    first_divergence: dict
    layers: int

    def to_dict(self):
        return {
            "layers": self.layers,
            "first_divergence": self.first_divergence,
            "pairs": {
                name: [item.to_dict() for item in items]
                for name, items in self.pairs.items()
            },
        }


def _flat(tensor):
    import torch

    if not isinstance(tensor, torch.Tensor):
        raise TypeError("captured state must be a torch tensor")
    return tensor.detach().to(torch.float32).reshape(-1).cpu()


def divergence(a_states, b_states, *, epsilon=1e-12):
    """Per-layer difference between two runs of the same input."""
    if len(a_states) != len(b_states):
        raise ValueError(
            f"runs captured {len(a_states)} and {len(b_states)} layers"
        )
    if not a_states:
        raise ValueError("no layers captured")
    metrics = []
    for index, (left, right) in enumerate(zip(a_states, b_states)):
        a = _flat(left)
        b = _flat(right)
        if a.shape != b.shape:
            raise ValueError(
                f"layer {index}: shapes {tuple(a.shape)} vs {tuple(b.shape)}"
            )
        difference = (a - b).norm().item()
        norm_a = a.norm().item()
        norm_b = b.norm().item()
        cosine = (
            (a @ b).item() / (norm_a * norm_b)
            if norm_a > 0 and norm_b > 0
            else 1.0
        )
        metrics.append(
            LayerMetric(
                layer=index,
                relative_l2=difference / max(norm_a, epsilon),
                cosine=max(-1.0, min(1.0, cosine)),
                max_abs=(a - b).abs().max().item(),
            )
        )
    return metrics


def first_divergence(metrics, *, cosine_floor=0.999, l2_ceiling=1e-3):
    """The first layer that is no longer numerically the same run.

    A layer counts as diverged when cosine similarity drops below ``cosine_floor``
    or the relative L2 error rises above ``l2_ceiling``. Both are needed: bf16
    attention can hold cosine at 1.0 while a few channels differ enough to change
    a sampled token.
    """
    for item in metrics:
        if item.cosine < cosine_floor or item.relative_l2 > l2_ceiling:
            return item.layer
    return None


class LayerProbe:
    """Capture every layer's output for one forward pass.

    Hooks are attached to the modules the caller passes, so the probe works with
    the served model, a HF model, or a hand-built test module without knowing
    which. The forward callable is supplied by the caller because input formatting
    differs between a memory server and a plain causal LM.
    """

    def __init__(self, layers):
        self.layers = list(layers)
        if not self.layers:
            raise ValueError("no layers to probe")

    def capture(self, forward):
        handles = []
        captured = []

        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            if hasattr(tensor, "last_hidden_state"):
                tensor = tensor.last_hidden_state
            captured.append(tensor)

        try:
            for layer in self.layers:
                handles.append(layer.register_forward_hook(hook))
            forward()
        finally:
            for handle in handles:
                handle.remove()
        if len(captured) != len(self.layers):
            raise RuntimeError(
                f"captured {len(captured)} of {len(self.layers)} layers; "
                "a layer may be skipped by the graph"
            )
        return captured


def analyze(captures, *, cosine_floor=0.999, l2_ceiling=1e-3):
    """Compare named captures pairwise; ``A`` is the reference run."""
    if "A" not in captures:
        raise ValueError("captures must include run 'A'")
    pairs = {}
    firsts = {}
    for name, states in captures.items():
        if name == "A":
            continue
        metrics = divergence(captures["A"], states)
        pairs[f"A-{name}"] = metrics
        firsts[f"A-{name}"] = first_divergence(
            metrics, cosine_floor=cosine_floor, l2_ceiling=l2_ceiling
        )
    return Divergence(pairs=pairs, first_divergence=firsts, layers=len(captures["A"]))


def layer_share(layer, total_layers):
    """Fraction of layers that must stay private if divergence starts at ``layer``."""
    if layer is None:
        return 0.0
    if total_layers <= 0:
        raise ValueError("total_layers must be positive")
    return layer / total_layers


def write_report(divergence_result, path, *, model_dir=None, geometry=None):
    payload = divergence_result.to_dict()
    if model_dir:
        payload["model_dir"] = str(model_dir)
        payload["model"] = geometry.name if geometry else Path(model_dir).name
        if geometry is None:
            geometry = from_config(model_dir)
        payload["total_layers"] = geometry.num_layers
        payload["layer_share"] = {
            name: layer_share(layer, geometry.num_layers)
            for name, layer in payload["first_divergence"].items()
        }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf8")
    return payload


def summarize(payload):
    lines = [f"{payload.get('model', 'model')}: {payload['layers']} probed layers"]
    for name, layer in payload["first_divergence"].items():
        share = payload.get("layer_share", {}).get(name)
        tail = f" ({share:.1%} of the model)" if share is not None else ""
        where = "never" if layer is None else f"L{layer}"
        lines.append(f"  {name}: first divergence at {where}{tail}")
    return "\n".join(lines)
