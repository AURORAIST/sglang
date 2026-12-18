#!/usr/bin/env bash
# Backend (sglang) launcher. The MemT server is an external service this project
# talks to over HTTP; nothing in memt_platform imports sglang itself.
# Self-bootstraps the project venv and fixes LD_LIBRARY_PATH, so it runs
# directly without manual exports:
#   bash start_backend.sh [/path/to/MemT-1.0-Nano] [extra sglang flags...]
# Override defaults via env: CUDA_VISIBLE_DEVICES, TP_SIZE, MEMT_PORT, HOST_IP,
# MEMT_STATE_DIRECTORY, MEM_FRACTION, MEMT_VENV, MEMT_MAX_HOST_STATE_BYTES,
# MEMT_AUTO_EVICT, MEMT_MAX_SESSIONS_PER_RANK, MEMT_MAX_INFLIGHT_COMMITS_PER_RANK.
set -eu

# ---- locate project root + venv (this script lives in <repo>/memledger_lab/platform/scripts) ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
VENV_DIR="${MEMT_VENV:-$PROJECT_ROOT/.venvs/memtsglang}"
if [ -x "$VENV_DIR/bin/python" ]; then
  export PATH="$VENV_DIR/bin:$PATH"
fi
OVERLAY_ROOT="${MEMT_OVERLAY_ROOT:-$PROJECT_ROOT/memt-sglang}"
SGLANG_ROOT="${MEMT_SGLANG_ROOT:-$PROJECT_ROOT/1211/sglang-0.5.16}"
python "$OVERLAY_ROOT/tools/sync_overlay.py" check --target "$SGLANG_ROOT"

# ---- fix GLIBCXX_3.4.31: prefer system libstdc++ over stale copies on LD_LIBRARY_PATH ----
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ---- defaults (all overridable via environment) ----
model="${1:-$PROJECT_ROOT/models/MemT-1.0-Nano}"
if [ $# -gt 0 ]; then shift; fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
export TP_SIZE="${TP_SIZE:-2}"
export MEMT_PORT="${MEMT_PORT:-30000}"
export HOST_IP="${HOST_IP:-127.0.0.1}"
export MEMT_STATE_DIRECTORY="${MEMT_STATE_DIRECTORY:-$SCRIPT_DIR/memt-state}"
export SGLANG_EXTERNAL_MODEL_PACKAGE=sglang.srt.models.memt
# Enable the host state pool so eviction/restore actually happen. Without
# MEMT_MAX_HOST_STATE_BYTES the host pool is disabled, ResidencyManager is never
# created, and no GPU<->CPU migration (incl. version-aware replica reuse) occurs.
export MEMT_MAX_HOST_STATE_BYTES="${MEMT_MAX_HOST_STATE_BYTES:-1073741824}"
export MEMT_AUTO_EVICT="${MEMT_AUTO_EVICT:-1}"

mkdir -p "$MEMT_STATE_DIRECTORY"

echo "[start_backend] venv=${VENV_DIR} gpu=${CUDA_VISIBLE_DEVICES} tp=${TP_SIZE} port=${MEMT_PORT} host_bytes=${MEMT_MAX_HOST_STATE_BYTES} auto_evict=${MEMT_AUTO_EVICT} model=${model}" >&2

exec sglang serve \
    --model-path "$model" --host "$HOST_IP" --port "$MEMT_PORT" \
    --tp-size "$TP_SIZE" --dp-size 1 --dtype bfloat16 \
    --enable-streaming-session --disable-radix-cache --chunked-prefill-size -1 \
    --disable-overlap-schedule --enable-metrics --stream-interval 1 \
    --max-prefill-tokens 24576 --max-total-tokens 65536 --max-running-requests 40 \
    --mem-fraction-static "${MEM_FRACTION:-0.6}" --mamba-ssm-dtype float32 \
    --json-model-override-args '{"memt_runtime":{"max_sessions_per_rank":40,"max_inflight_commits_per_rank":40,"min_kv_tokens":2048}}' \
    "$@"
