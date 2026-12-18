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
SGLANG_BIN="${SGLANG_BIN:-$(dirname "$PYTHON_BIN")/sglang}"
OVERLAY_ROOT="${MEMT_OVERLAY_ROOT:-$PROJECT_ROOT/memt-sglang}"
SGLANG_ROOT="${MEMT_SGLANG_ROOT:-$PROJECT_ROOT/1211/sglang-0.5.16}"
"$PYTHON_BIN" "$OVERLAY_ROOT/tools/sync_overlay.py" check --target "$SGLANG_ROOT"

# Capacity is a deployment choice, not a constant: the many-tenant runs need one
# logical session per tenant, and the chunk sweep moves the prefill boundary.
# Defaults keep the single-session shadow runs unchanged.
MAX_SESSIONS="${MEMT_MAX_SESSIONS:-6}"
MAX_INFLIGHT="${MEMT_MAX_INFLIGHT_COMMITS:-2}"
MIN_KV_TOKENS="${MEMT_MIN_KV_TOKENS:-2048}"
PREFILL_TOKENS="${PREFILL_TOKENS:-16384}"
MAX_RUNNING="${MAX_RUNNING:-8}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:--1}"

# MemT validates disable_radix_cache=True at startup, so the radix cache is not a
# knob: a KV hit rate has to come from MemT's own resident counters, not from
# SGLang's prefix cache.
exec "$SGLANG_BIN" serve \
    --model-path "$MODEL_PATH" \
    --port "${MEMT_PORT:-30000}" \
    --tp-size "$TP_SIZE" --max-prefill-tokens "$PREFILL_TOKENS" \
    --max-total-tokens "${MAX_TOTAL_TOKENS:-65536}" \
    --max-running-requests "$MAX_RUNNING" \
    --mem-fraction-static "${MEM_FRACTION:-0.60}" --dtype bfloat16 \
    --attention-backend triton --sampling-backend pytorch \
    --linear-attn-backend triton --mamba-ssm-dtype float32 \
    --moe-runner-backend triton --disable-custom-all-reduce \
    --disable-radix-cache --disable-overlap-schedule \
    --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" \
    --enable-streaming-session \
    --json-model-override-args "$(printf '{"memt_runtime":{"max_sessions_per_rank":%s,"max_inflight_commits_per_rank":%s,"min_kv_tokens":%s}}' \
        "$MAX_SESSIONS" "$MAX_INFLIGHT" "$MIN_KV_TOKENS")" \
    "$@"
