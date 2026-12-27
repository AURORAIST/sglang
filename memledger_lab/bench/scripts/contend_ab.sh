#!/usr/bin/env bash
# Two arms over the ``contend`` profile: who keeps the GPU tier when it is scarce.
#
# The GPU tier is deliberately smaller than the session count (4 published slots
# for 8 sessions), so residency is the scarce resource and the victim policy has
# to decide who keeps it. ``arrival`` runs the default: no tenant wins, the
# coldest session without an in-flight request is displaced. ``quota`` gives the
# high-frequency group a static weight, which is the anti-pattern the report has
# to catch -- the cost moves to the low-frequency group instead of staying with
# the tenant that created the pressure.
set -euo pipefail

ROOT="${ROOT:-/home/lxy/infra/1211}"
LAB="$ROOT/memt-sglang/memledger_lab"
PY="$ROOT/.venvs/memtsglang/bin/python"
MODEL="$ROOT/models/MemT-1.0-Nano"
TRACE="$ROOT/dataset/traces/nano5000"
OUT="${OUT:-$ROOT/experiment-runs/contend-ab}"
WAVES="${WAVES:-10}"
PORT="${PORT:-30100}"
GPU="${GPU:-0,1}"
TP="${TP:-2}"
ARM="${ARM:-both}"
URL="http://127.0.0.1:$PORT"

mkdir -p "$OUT/logs"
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
  # Every session retains its native KV (the client's default), but the engine
  # has one req slot and one mamba slot per MAX_RUNNING request. With more
  # sessions than that, an idle retained session holds those slots and no
  # prefill can be admitted at all: reactive reclaim returns the least recently
  # used idle session's physical KV (its matrix and token history survive) so
  # the next turn is admitted instead of hanging behind a full pool.
  setsid env CUDA_VISIBLE_DEVICES="$GPU" MEMT_PORT="$PORT" TP_SIZE="$TP" \
    MEMT_PYTHON="$PY" \
    MEMT_MAX_SESSIONS=8 MEMT_MAX_GPU_PUBLISHED_SLOTS=4 \
    MEMT_MAX_HOST_STATE_BYTES=4294967296 MEMT_AUTO_EVICT=1 \
    MEMT_SLOT_POLICY=lazy MEMT_MAX_INFLIGHT_COMMITS=2 \
    MEMT_KV_PRESSURE_RECLAIM="${MEMT_KV_PRESSURE_RECLAIM:-1}" \
    MEMT_FAIR_GUARD=1 MEMT_VDQ_RAW=1 MAX_RUNNING=8 MAX_TOTAL_TOKENS=131072 \
    PREFILL_TOKENS=8192 "$@" \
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
  rm -rf "$dir"
  echo "=== $arm: starting server" >&2
  start_server "$OUT/logs/server-$arm.log" "$@"
  echo "=== $arm: replaying $WAVES waves" >&2
  "$PY" "$LAB/pipeline.py" run --url "$URL" --trace "$TRACE" \
    --profile contend --waves "$WAVES" --output-tokens 64 --label "$arm" --out "$dir"
  "$PY" "$LAB/bench/python/report.py" "$dir" >"$dir/summary_core.json"
  stop_server
  echo "=== $arm: done" >&2
}

if [ "$ARM" = "both" ] || [ "$ARM" = "arrival" ]; then
  # EXTRA_ENV appends server env assignments, which win over the defaults above.
  run_arm arrival MEMT_POLICY=lru ${EXTRA_ENV:-}
fi
if [ "$ARM" = "both" ] || [ "$ARM" = "quota" ]; then
  run_arm quota MEMT_POLICY=space-fair ${EXTRA_ENV:-} \
    MEMT_TENANT_WEIGHTS='{"heavy-00":3.0,"heavy-01":3.0,"heavy-02":3.0,"heavy-03":3.0}'
fi
