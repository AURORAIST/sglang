#!/bin/bash
set -eu

# Default model path if not provided
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
MODEL_PATH="${1:-$PROJECT_ROOT/models/MemT-1.0-Nano}"
shift || true

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export TP_SIZE="${TP_SIZE:-2}"

export MEMT_STATE_DIRECTORY="${MEMT_STATE_DIRECTORY:-./memt-state}"
PYTHON_BIN="$(command -v "${MEMT_PYTHON:-python}")"
if [ -z "$PYTHON_BIN" ]; then
  echo "start_nano.sh: python not on PATH; set MEMT_PYTHON to the venv python" >&2
  exit 1
fi
SGLANG_BIN="${SGLANG_BIN:-$(dirname "$PYTHON_BIN")/sglang}"
OVERLAY_ROOT="${MEMT_OVERLAY_ROOT:-$PROJECT_ROOT/memt-sglang}"
SGLANG_ROOT="${MEMT_SGLANG_ROOT:-$PROJECT_ROOT/sglang-0.5.16}"
# The editable install may point at a tree that has since moved; the source of
# truth is always the overlay-applied SGLang next to this repository.
export PYTHONPATH="$SGLANG_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" "$OVERLAY_ROOT/tools/sync_overlay.py" check --target "$SGLANG_ROOT"

# Capacity is a deployment choice, not a constant: the many-tenant runs need one
# logical session per tenant, and the chunk sweep moves the prefill boundary.
# The converged baseline is 24 resident GPU slots over 32 host slots for 40
# logical sessions, with the adaptive published budget starting at 8 slots.
MAX_SESSIONS="${MEMT_MAX_SESSIONS:-40}"
MAX_INFLIGHT="${MEMT_MAX_INFLIGHT_COMMITS:-2}"
MIN_KV_TOKENS="${MEMT_MIN_KV_TOKENS:-2048}"
# L1 declares the tri-pool shape explicitly so a deployment can be identified by
# its capacity alone. Defaults follow the converged 24-slot baseline.
RESIDENT_SLOTS="${MEMT_RESIDENT_SLOTS:-24}"
CANDIDATE_SLOTS="${MEMT_CANDIDATE_SLOTS:-2}"
HOST_SLOTS="${MEMT_HOST_SLOTS:-32}"
KV_UNITS="${MEMT_KV_UNITS:-3477}"
# Oversubscribing logical sessions is valid only with lazy automatic tiering.
# The default 40-over-24 shape relies on both eviction and a host byte budget;
# baseline mode still disables migration because host_capacity_bytes becomes 0.
export MEMT_SLOT_POLICY="${MEMT_SLOT_POLICY:-lazy}"
export MEMT_AUTO_EVICT="${MEMT_AUTO_EVICT:-1}"
# Adaptive budget is part of the default baseline: initial/min 8 slots, growing
# up to the provisioned 24-slot ceiling under capacity pressure.
export MEMT_ADAPTIVE_BUDGET="${MEMT_ADAPTIVE_BUDGET:-1}"
export MEMT_ADAPTIVE_BUDGET_INITIAL_SLOTS="${MEMT_ADAPTIVE_BUDGET_INITIAL_SLOTS:-8}"
export MEMT_ADAPTIVE_BUDGET_MIN_SLOTS="${MEMT_ADAPTIVE_BUDGET_MIN_SLOTS:-8}"
export MEMT_ADAPTIVE_BUDGET_INTERVAL_MS="${MEMT_ADAPTIVE_BUDGET_INTERVAL_MS:-200}"
# The host tier needs a byte budget or it holds nothing: with the default lazy
# slot policy, 0 would leave every offloaded session without a home. 4 GiB is a
# ceiling, not an allocation; the effective cap is host_slots x session_bytes.
export MEMT_MAX_HOST_STATE_BYTES="${MEMT_MAX_HOST_STATE_BYTES:-4294967296}"
PREFILL_TOKENS="${PREFILL_TOKENS:-16384}"
# Eight requests would leave most of forty sessions outside the batch, which
# measures SGLang's admission cap rather than MemT's scheduling.
MAX_RUNNING="${MAX_RUNNING:-24}"
# Off by default. Query chunking needs MEMT_EXPERIMENT_QUERY_CHUNKS=1 and a
# positive CHUNKED_PREFILL_SIZE >= MEMT_PREFILL_TILE; otherwise startup keeps
# chunked prefill disabled so query chunking never alters commit slicing.
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:--1}"
# Decode is launch-bound without a graph: the step cost is flat at ~71 ms for
# every batch size, so replaying a captured decode step is where the remaining
# throughput sits. Off by default; MEMT_DECODE_GRAPH=1 turns it on.
GRAPH_FLAGS=()
# The numerical profile and the engine flag must agree on every rank.
if [[ "${MEMT_NUMERICS:-auto}" == strict ]]; then
  GRAPH_FLAGS+=(--enable-deterministic-inference)
fi
if [[ "${MEMT_DECODE_GRAPH:-0}" == 1 ]]; then
  GRAPH_FLAGS+=(--cuda-graph-backend-decode breakable
               --cuda-graph-max-bs-decode "${MEMT_DECODE_GRAPH_BS:-24}")
fi
if [[ "${MEMT_PREFILL_GRAPH:-0}" == 1 ]]; then
  # Prefill gears are token counts, not batch sizes: "max-bs-prefill 8" captures
  # {4, 8} and vetoes every real prefill as over-gear, so the graph is captured
  # and never replayed. Cover the shapes a merged commit and a query prefill
  # actually produce, and make the largest gear the cap.
  PREFILL_GEARS="${MEMT_PREFILL_GRAPH_BS:-128 256 512 1024 2048 4096 8192}"
  PREFILL_GEAR_MAX="${MEMT_PREFILL_GRAPH_MAX:-8192}"
  GRAPH_FLAGS+=(--cuda-graph-backend-prefill breakable
                --cuda-graph-max-bs-prefill "$PREFILL_GEAR_MAX"
                --cuda-graph-bs-prefill $PREFILL_GEARS)
fi

# MemT validates disable_radix_cache=True at startup, so the radix cache is not a
# knob: a KV hit rate has to come from MemT's own resident counters, not from
# SGLang's prefix cache.
exec "$SGLANG_BIN" serve \
    --model-path "$MODEL_PATH" \
    --port "${MEMT_PORT:-30000}" \
    --tp-size "$TP_SIZE" --max-prefill-tokens "$PREFILL_TOKENS" \
    --max-total-tokens "${MAX_TOTAL_TOKENS:-131072}" \
    --max-running-requests "$MAX_RUNNING" \
    --mem-fraction-static "${MEM_FRACTION:-0.60}" --dtype bfloat16 \
    --attention-backend triton --sampling-backend pytorch \
    --linear-attn-backend triton --mamba-ssm-dtype float32 \
    --moe-runner-backend triton --disable-custom-all-reduce \
    --disable-radix-cache --disable-overlap-schedule \
    --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" \
    --enable-streaming-session \
    --json-model-override-args "$(printf '{"memt_runtime":{"max_sessions_per_rank":%s,"max_inflight_commits_per_rank":%s,"min_kv_tokens":%s,"resident_slots":%s,"candidate_slots":%s,"host_slots":%s,"kv_units":%s}}' \
        "$MAX_SESSIONS" "$MAX_INFLIGHT" "$MIN_KV_TOKENS" \
        "$RESIDENT_SLOTS" "$CANDIDATE_SLOTS" "$HOST_SLOTS" "$KV_UNITS")" \
    "${GRAPH_FLAGS[@]}" \
    "$@"
