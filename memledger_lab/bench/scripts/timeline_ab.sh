#!/usr/bin/env bash
# Matched plans, common tenant weights. One new output directory per run.
set -euo pipefail

ROOT="${ROOT:-/home/lxy/infra/1211}"
LAB="$ROOT/memt-sglang/memledger_lab"
PY="$ROOT/.venvs/memtsglang/bin/python"
MODEL="$ROOT/models/MemT-1.0-Nano"
TRACE="${TRACE:-$ROOT/dataset/mixed_trace_15k}"
OUT="${OUT:-$ROOT/experiment-runs/timeline-ab-$(date +%s)-$$}"
PORT="${PORT:-30110}"
# The 65 GB Nano model leaves one card without room for a state pool at TP1;
# two cards are the smallest deployment where 40 sessions can be resident.
GPU="${GPU:-0,1}"
TP="${TP:-2}"
ARM="${ARM:-both}"
PROFILE="${PROFILE:-multi40}"
WINDOW_HOURS="${WINDOW_HOURS:-24}"
SPEEDUP="${SPEEDUP:-50}"
PER_DAY="${PER_DAY:-quiet=16,heavy=32}"
TURN_MS="${TURN_MS:-3000}"
# The declared resident pool (21 slots) is the GPU cap: no state byte budget is
# passed, so 40 sessions have to share it and overflow to the 21-slot host tier,
# exercising eviction/restore. Set GPU_STATE_BYTES only to grow the GPU pool.
GPU_SLOTS="${GPU_SLOTS:-}"
GPU_STATE_BYTES="${GPU_STATE_BYTES:-}"
SESSIONS="${SESSIONS:-40}"
# Native concurrency follows the token pool as well: every admitted sequence
# needs at least MIN_KV_TOKENS of it, so MAX_TOTAL_TOKENS bounds how many can be
# in flight. A hand-set count below the session count only adds rejections.
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-131072}"
MIN_KV_TOKENS="${MIN_KV_TOKENS:-2048}"
KV_SLOTS=$(( MAX_TOTAL_TOKENS / MIN_KV_TOKENS ))
RUNNING="${RUNNING:-$(( SESSIONS < KV_SLOTS ? SESSIONS : KV_SLOTS ))}"
# Commit payloads are forwarded in tiles. At the 64-token default a turn's
# 700-token commit costs eleven prefill steps, and commits alone held half the
# run; 512 keeps decode gaps the same and cuts that to a third.
export MEMT_PREFILL_TILE="${MEMT_PREFILL_TILE:-512}"
# Decode is launch-bound without a graph (71 ms/step, flat from batch 1 to 19).
# Replay drops the inter-token gap from 75 ms to 9 ms; 0 falls back to eager.
export MEMT_DECODE_GRAPH="${MEMT_DECODE_GRAPH:-1}"
URL="http://127.0.0.1:$PORT"

mkdir -p "$OUT/logs"
EXTRA=()
if [[ "${SKEW80:-0}" == 1 ]]; then EXTRA+=(--skew80); fi
"$PY" "$LAB/pipeline.py" plan --trace "$TRACE" --out "$OUT/plan" \
  --profile "$PROFILE" --timeline --window-hours "$WINDOW_HOURS" --speedup "$SPEEDUP" \
  --sessions-per-day "$PER_DAY" --turn-interval-ms "$TURN_MS" --output-tokens 64 \
  --arrival "${ARRIVAL:-spread}" --revisit-ms "${REVISIT_MS:-0}" "${EXTRA[@]}"
SERVER_PID=""

stop_server() {
  if [ -n "$SERVER_PID" ]; then
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 2
    done
    kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT

start_server() {
  local log="$1"
  shift
  # A server left over from another attempt would answer the readiness probe
  # while this arm's own process is still loading; fail instead of measuring it.
  if curl -sf "$URL/memt/capabilities" >/dev/null 2>&1; then
    echo "port $PORT already serves MemT; stop it or pick another PORT" >&2
    return 1
  fi
  # Sessions outlive their own turn and keep native KV, while the engine has
  # only MAX_RUNNING req/mamba slots. Reactive reclaim returns the least
  # recently used idle session's physical KV before an admission pass is
  # refused, so 40 sessions can share 8 native slots instead of hanging.
  setsid env CUDA_VISIBLE_DEVICES="$GPU" MEMT_PORT="$PORT" TP_SIZE="$TP" \
    MEMT_PYTHON="$PY" \
    MEMT_MAX_SESSIONS="$SESSIONS" MEMT_MAX_GPU_PUBLISHED_SLOTS="$GPU_SLOTS" \
    MEMT_MAX_GPU_STATE_BYTES="$GPU_STATE_BYTES" \
    MEMT_MAX_HOST_STATE_BYTES=4294967296 MEMT_AUTO_EVICT=1 \
    MEMT_SLOT_POLICY=lazy MEMT_MAX_INFLIGHT_COMMITS="${MEMT_MAX_INFLIGHT_COMMITS:-2}" \
    MEMT_KV_PRESSURE_RECLAIM="${MEMT_KV_PRESSURE_RECLAIM:-1}" \
    MEMT_FAIR_GUARD=1 MEMT_VDQ_RAW=1 MAX_RUNNING="$RUNNING" \
    MAX_TOTAL_TOKENS="$MAX_TOTAL_TOKENS" PREFILL_TOKENS=8192 "$@" \
    bash "$LAB/bench/scripts/start_nano.sh" "$MODEL" >"$log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 240); do
    if curl -sf "$URL/memt/capabilities" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  echo "server did not come up; last log lines:" >&2
  tail -30 "$log" >&2
  return 1
}

run_arm() {
  local arm="$1"
  shift
  local dir="$OUT/$arm"
  test ! -e "$dir" || return 1
  echo "=== $arm: starting server" >&2
  start_server "$OUT/logs/server-$arm.log" "$@"
  echo "=== $arm: replaying ${WINDOW_HOURS}h at ${SPEEDUP}x" >&2
  "$PY" "$LAB/pipeline.py" run --url "$URL" --trace "$TRACE" \
    --plan "$OUT/plan" --label "$arm" --out "$dir"
  "$PY" "$LAB/bench/python/report.py" "$dir" >"$dir/summary_core.json"
  stop_server
  echo "=== $arm: done" >&2
}

if [ "$ARM" = "both" ] || [ "$ARM" = "arrival" ]; then
  run_arm arrival MEMT_POLICY=lru
fi
if [ "$ARM" = "both" ] || [ "$ARM" = "quota" ]; then
  run_arm quota MEMT_POLICY=space-fair
fi
