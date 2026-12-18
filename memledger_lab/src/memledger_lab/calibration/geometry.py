"""Static geometry of a MemT checkpoint, derived from ``config.json`` alone.

The released Nano checkpoint splits its 40 layers into 30 linear-attention
layers and 10 full-attention layers (``full_attention_interval=4``). The split
decides where state lives, and the two halves must be counted differently:

* a full-attention layer carries the **memory matrix** (one private state per
  session, shape ``(num_heads, head_dim, head_dim)``, fp32) *and* the KV cache
  of its tokens;
* a linear-attention layer carries a **recurrent state** and a short
  convolution window, neither of which is KV.

So ``memory_bytes`` is a per-session constant (the reason a memory server needs
slots at all), while ``kv_bytes_per_token`` is a per-token rate. Mixing the two
is the mistake this module exists to prevent: they are compared in
``break_even`` by converting bytes into "KV token equivalents".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DTYPE_BYTES = {
    "bfloat16": 2,
    "float16": 2,
    "float32": 4,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
    "int8": 1,
}

MIB = 1024 * 1024
GIB = 1024 * MIB


def dtype_bytes(name):
    try:
        return DTYPE_BYTES[name]
    except KeyError:
        raise ValueError(
            f"Unknown dtype {name!r}; expected one of {sorted(DTYPE_BYTES)}"
        ) from None


def human_bytes(count):
    """Bytes as the largest binary unit that keeps three significant digits."""
    value = float(count)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(value) < 1024 or unit == "GiB":
            return f"{value:.3g} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class ModelGeometry:
    """Byte-level shape of one checkpoint at one serving dtype.

    ``tp`` divides the *replicated* parts only. Memory matrices and KV heads are
    sharded by attention head, so each rank holds ``1/tp`` of them; the conv
    window is sharded the same way in ``KimiLinearStateShape``.
    """

    name: str
    hidden_size: int
    num_layers: int
    full_attention_layers: tuple[int, ...]
    kv_heads: int
    head_dim: int
    attn_dtype_bytes: int
    memory_heads: int
    memory_head_dim: int
    memory_dtype_bytes: int
    linear_heads: int
    linear_head_dim: int
    linear_key_heads: int
    linear_key_head_dim: int
    conv_kernel: int
    state_dtype_bytes: int
    chunk_tokens: int
    tp: int = 1

    # ---- per-session state (constant in history length) ------------------

    @property
    def memory_layers(self):
        """Layers whose state is a matrix memory: the full-attention ones."""
        return self.full_attention_layers

    @property
    def recurrent_layers(self):
        return tuple(
            layer
            for layer in range(self.num_layers)
            if layer not in set(self.full_attention_layers)
        )

    @property
    def memory_bytes(self):
        """One session's matrix memory, FP32 because the released kernels store it so.

        ``state_bytes_per_session`` in the engine multiplies the declared shape
        by ``torch.float32.itemsize`` regardless of the serving attention dtype,
        which is why this term does not follow ``attn_dtype_bytes``.
        """
        per_layer = self.memory_heads * self.memory_head_dim**2 * 4 // self.tp
        return len(self.memory_layers) * per_layer

    @property
    def recurrent_state_bytes(self):
        per_layer = (
            self.linear_heads
            * self.linear_head_dim
            * self.linear_head_dim
            * self.state_dtype_bytes
        ) // self.tp
        return len(self.recurrent_layers) * per_layer

    @property
    def conv_state_bytes(self):
        width = self.linear_heads * self.linear_head_dim + 2 * (
            self.linear_key_heads * self.linear_key_head_dim
        )
        per_layer = (self.conv_kernel - 1) * width * self.state_dtype_bytes // self.tp
        return len(self.recurrent_layers) * per_layer

    @property
    def mamba_bytes(self):
        """Fixed recurrent footprint: conv window plus SSM state, no KV."""
        return self.conv_state_bytes + self.recurrent_state_bytes

    @property
    def session_bytes(self):
        """Everything a session pins while resident: memory matrix + recurrent state."""
        return self.memory_bytes + self.mamba_bytes

    # ---- per-token state (linear in history length) ----------------------

    @property
    def kv_bytes_per_token(self):
        """K and V for one token in every full-attention layer, on one rank."""
        per_layer = 2 * self.kv_heads * self.head_dim * self.attn_dtype_bytes
        return len(self.full_attention_layers) * per_layer // self.tp

    def kv_bytes(self, tokens):
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        return self.kv_bytes_per_token * int(tokens)

    def kv_token_equivalents(self, count_bytes):
        """How many KV tokens a fixed byte count is worth."""
        return count_bytes / self.kv_bytes_per_token

    # ---- capacity --------------------------------------------------------

    def slots(self, hbm_bytes, reserve_bytes=0):
        """Resident sessions a single rank can hold, ignoring KV pressure."""
        budget = hbm_bytes - reserve_bytes
        if budget < 0:
            raise ValueError("reserve exceeds the HBM budget")
        return int(budget // self.session_bytes)

    def to_dict(self):
        return {
            "name": self.name,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "full_attention_layers": list(self.full_attention_layers),
            "tp": self.tp,
            "memory_bytes": self.memory_bytes,
            "mamba_bytes": self.mamba_bytes,
            "conv_state_bytes": self.conv_state_bytes,
            "recurrent_state_bytes": self.recurrent_state_bytes,
            "session_bytes": self.session_bytes,
            "kv_bytes_per_token": self.kv_bytes_per_token,
        }

    def describe(self):
        """Human-readable block used by the calibration CLI."""
        return "\n".join(
            [
                f"{self.name}  tp={self.tp}",
                f"  layers: {self.num_layers} "
                f"({len(self.memory_layers)} full-attention, "
                f"{len(self.recurrent_layers)} linear)",
                f"  memory matrix / session: {human_bytes(self.memory_bytes)}",
                f"  recurrent state:        {human_bytes(self.recurrent_state_bytes)}",
                f"  conv window:            {human_bytes(self.conv_state_bytes)}",
                f"  fixed per session:      {human_bytes(self.session_bytes)}",
                f"  KV per token:           {human_bytes(self.kv_bytes_per_token)}",
            ]
        )


def from_config(config_path, *, name=None, kv_dtype=None, state_dtype="bfloat16", tp=1):
    """Build geometry from a checkpoint directory or its ``config.json``."""
    path = Path(config_path)
    if path.is_dir():
        path = path / "config.json"
    fields = json.loads(path.read_text(encoding="utf8"))
    if "backbone_configs" not in fields or "memt" not in fields:
        raise ValueError(f"{path} is not a MemT config (no backbone_configs/memt)")
    text = fields["backbone_configs"]["text_config"]
    memt = fields["memt"]
    layers = text["num_hidden_layers"]
    interval = text.get("full_attention_interval")
    if interval:
        full = tuple(i for i in range(layers) if (i + 1) % interval == 0)
    else:
        types = text.get("layer_types") or []
        full = tuple(i for i, kind in enumerate(types) if kind == "full_attention")
    if not full:
        raise ValueError("config declares no full-attention layer, so there is no KV")
    if tp < 1:
        raise ValueError("tp must be a positive integer")
    return ModelGeometry(
        name=name or fields.get("memt_checkpoint_id") or path.parent.name,
        hidden_size=text["hidden_size"],
        num_layers=layers,
        full_attention_layers=full,
        kv_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"],
        attn_dtype_bytes=dtype_bytes(kv_dtype or text.get("dtype", "bfloat16")),
        memory_heads=memt["num_memory_heads"],
        memory_head_dim=text["head_dim"],
        memory_dtype_bytes=4,
        linear_heads=text["linear_num_value_heads"],
        linear_head_dim=text["linear_value_head_dim"],
        linear_key_heads=text["linear_num_key_heads"],
        linear_key_head_dim=text["linear_key_head_dim"],
        conv_kernel=text["linear_conv_kernel_dim"],
        state_dtype_bytes=dtype_bytes(state_dtype),
        chunk_tokens=memt["chunk_tokens"],
        tp=tp,
    )


@dataclass
class CapacityPoint:
    """A servable configuration at one HBM budget."""

    hbm_gib: float
    reserve_gib: float
    kv_tokens: int
    sessions: int
    geometry: ModelGeometry
    notes: list = field(default_factory=list)

    def to_dict(self):
        return {
            "hbm_gib": self.hbm_gib,
            "reserve_gib": self.reserve_gib,
            "kv_tokens": self.kv_tokens,
            "sessions": self.sessions,
            "notes": list(self.notes),
        }


def capacity_curve(geometry, hbm_gib, reserve_gib, sessions=None, slot_fraction=0.5):
    """Split a rank's HBM into session slots and KV tokens.

    ``reserve_gib`` is the weight and activation budget neither pool may touch.
    Pass ``sessions`` to price a planned slot count exactly; otherwise
    ``slot_fraction`` of the remainder goes to session state and the rest to KV.
    Both pools draw on the same HBM, so a slot count that exhausts the budget is
    an error rather than a clamp.
    """
    total = int(hbm_gib * GIB) - int(reserve_gib * GIB)
    if total <= 0:
        raise ValueError("reserve_gib leaves no HBM for the pools")
    if sessions is None:
        if not 0 < slot_fraction < 1:
            raise ValueError("slot_fraction must be in (0, 1)")
        sessions = int(total * slot_fraction // geometry.session_bytes)
    if sessions < 0:
        raise ValueError("sessions must be non-negative")
    kv_bytes = total - sessions * geometry.session_bytes
    if kv_bytes < 0:
        raise ValueError(
            f"{sessions} slots need {sessions * geometry.session_bytes} bytes but "
            f"only {total} are free; lower the slot count"
        )
    return CapacityPoint(
        hbm_gib=hbm_gib,
        reserve_gib=reserve_gib,
        kv_tokens=int(kv_bytes // geometry.kv_bytes_per_token),
        sessions=sessions,
        geometry=geometry,
    )
