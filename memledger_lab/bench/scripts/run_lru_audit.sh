#!/bin/bash
# One fixed, ordered Commit->Publish trajectory under an opt-in LRU audit.
#
# Shadow KV is off, the pressure-reclaim switch keeps its production semantics,
# and the only difference between the "on" and "off" arms is MEMT_LRU_AUDIT.
set -eu

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
TAG="${TAG:-on}"
GPU="${GPU:-6}"
PORT="${PORT:-30006}"
MODEL="${MODEL:-$PROJECT_ROOT/models/MemT-1.0-Nano}"
if [ "$TAG" = "on" ]; then
  RUN_DIR="${RUN_DIR:-$PROJECT_ROOT/experiment-runs/lru-audit}"
else
  RUN_DIR="${RUN_DIR:-$PROJECT_ROOT/experiment-runs/lru-audit-$TAG}"
fi
PY="${MEMT_PYTHON:-$PROJECT_ROOT/.venvs/memtsglang/bin/python}"

export MEMT_PYTHON="$PY"
export CUDA_VISIBLE_DEVICES="$GPU"
export MEMT_PORT="$PORT"
export TP_SIZE=1
export PREFILL_TOKENS=16384
export MEMT_MAX_SESSIONS="${MEMT_MAX_SESSIONS:-4}"
export MEMT_MAX_INFLIGHT_COMMITS=2
export MEMT_MIN_KV_TOKENS="${MEMT_MIN_KV_TOKENS:-1024}"
export MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-2048}"
export MAX_RUNNING=8
export MEM_FRACTION="${MEM_FRACTION:-0.80}"
export MEMT_KV_PRESSURE_RECLAIM="${MEMT_KV_PRESSURE_RECLAIM:-1}"
export MEMT_SLOT_POLICY=lazy
export MEMT_MAX_HOST_STATE_BYTES=0
export MEMT_AUTO_EVICT=0
export MEMT_AUTO_PREFETCH=0
export MEMT_SHADOW_KV=0
if [ "$TAG" = "off" ]; then
  export MEMT_LRU_AUDIT=0
else
  export MEMT_LRU_AUDIT=1
fi
export MEMT_LRU_AUDIT_DIR="$RUN_DIR/raw"
export MEMT_LRU_AUDIT_SALT=lru-audit
export MEMT_STATE_DIRECTORY="$RUN_DIR/state"
mkdir -p "$RUN_DIR/state"

SEG_TOKENS="${SEG_TOKENS:-700}"
NEXT_TOKENS="${NEXT_TOKENS:-120}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-8}"
SEED="${SEED:-17}"
SHAPE="${SHAPE:-directed}"

mkdir -p "$RUN_DIR/raw"
rm -f "$RUN_DIR/raw/"*.jsonl
: >"$RUN_DIR/raw/server.log"

"$PROJECT_ROOT/memt-sglang/memledger_lab/bench/scripts/start_nano.sh" "$MODEL" \
  >>"$RUN_DIR/raw/server.log" 2>&1 &
SERVER=$!
cleanup() {
  kill "$SERVER" 2>/dev/null || true
  wait "$SERVER" 2>/dev/null || true
}
trap cleanup EXIT

ready=0
for _ in $(seq 1 900); do
  if curl -sf "http://127.0.0.1:$PORT/memt/capabilities" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
if [ "$ready" -ne 1 ]; then
  echo "server did not become ready; tail of $RUN_DIR/raw/server.log:" >&2
  tail -40 "$RUN_DIR/raw/server.log" >&2 || true
  exit 1
fi

set +e
"$PY" "$PROJECT_ROOT/memt-sglang/memledger_lab/bench/python/lru_audit_trace.py" \
  --base-url "http://127.0.0.1:$PORT" \
  --out "$RUN_DIR/raw/client.jsonl" \
  --seg-tokens "$SEG_TOKENS" \
  --next-tokens "$NEXT_TOKENS" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --shape "$SHAPE" \
  --seed "$SEED"
TRACE_STATUS=$?
set -e

"$PY" "$PROJECT_ROOT/memt-sglang/memledger_lab/bench/python/lru_audit_meta.py" \
  --run-dir "$RUN_DIR" --port "$PORT" --gpu "$GPU" --model "$MODEL" \
  --seed "$SEED" --seg-tokens "$SEG_TOKENS" --next-tokens "$NEXT_TOKENS" \
  --max-new-tokens "$MAX_NEW_TOKENS" --tag "$TAG" --shape "$SHAPE"

cleanup
trap - EXIT

if [ "$TAG" = "off" ]; then
  echo "control arm finished (audit off): $RUN_DIR/raw/client.jsonl"
else
  if [ -n "${CONTROL_RUN:-}" ]; then
    "$PY" "$PROJECT_ROOT/memt-sglang/memledger_lab/bench/python/lru_audit_report.py" \
      --run "$RUN_DIR" --control "$CONTROL_RUN"
  else
    "$PY" "$PROJECT_ROOT/memt-sglang/memledger_lab/bench/python/lru_audit_report.py" \
      --run "$RUN_DIR"
  fi
fi
exit "$TRACE_STATUS"
