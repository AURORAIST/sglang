#!/usr/bin/env bash
# Measure one thing at a time, the way the report measures it.
#
# The report does not run one giant matrix; it reports a measurement (first
# token, recovery cost, hit rate, accuracy) and compares systems on it. This
# script follows that shape: pick one item, get that item's numbers.
#
# Usage:
#   bash measure_metrics.sh ttft       # M1/M3/M6/M7 first token, hit rate, stalls, qps
#   bash measure_metrics.sh recovery   # M4 recovery cost (non-resident -> resident)
#   bash measure_metrics.sh quality    # M9 downstream recall accuracy
#   bash measure_metrics.sh chunks     # M10 block-size / commit-depth Pareto
#   bash measure_metrics.sh shadow     # M2/M11 shadow first query and publish latency
#   bash measure_metrics.sh all
#
# Environment:
#   SMOKE=1        minimal sizes, to validate the plumbing
#   GPUS="6 1"     devices and TP size (default: auto-detect)
#   WAVES=8        batches per arm

set -eu

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

PY="${SHADOW_PY:-$SCRIPT_DIR/../../../.venvs/memtsglang/bin/python}"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
TRACE_ROOT="${MEMT_TRACE_ROOT:-$PROJECT_ROOT/1211/dataset/traces}"
MODEL="${MEMT_MODEL:-$PROJECT_ROOT/models/MemT-1.0-Nano}"
OUT="${MEMT_OUT:-$PROJECT_ROOT/experiment-runs/metrics/$(date +%Y%m%d_%H%M%S)}"
PORT="${MEMT_PORT:-30000}"
URL="http://127.0.0.1:$PORT"
export MEMT_AUDIT_TOKEN="${MEMT_AUDIT_TOKEN:-memt-acceptance}"

ITEM="${1:-ttft}"
WAVES="${WAVES:-8}"
if [ "${SMOKE:-0}" = "1" ]; then
    WAVES=1
fi
mkdir -p "$OUT/logs"

# ---- GPUs -------------------------------------------------------------------
pick_gpus() {
    "$PY" - <<'PY'
import sys, torch
pair_need, single_need = 55.0, 75.0
free = [torch.cuda.mem_get_info(i)[0] / 2**30 for i in range(torch.cuda.device_count())]
pair = [i for i, value in enumerate(free) if value >= pair_need][:2]
if len(pair) == 2:
    print(f"{pair[0]},{pair[1]} 2"); sys.exit(0)
single = [i for i, value in enumerate(free) if value >= single_need][:1]
if single:
    print(f"{single[0]} 1"); sys.exit(0)
sys.exit(f"Insufficient GPU memory: {[round(v) for v in free]}")
PY
}
if [ -z "${GPUS:-}" ]; then GPUS="$(pick_gpus)"; fi
read -r DEVICES TP <<<"$GPUS"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$DEVICES}"
export TP_SIZE="${TP_SIZE:-$TP}"
# A TP1 deployment carries the whole weight set on one card, so the default TP2
# fraction would leave the model bigger than the memory it is allowed to use.
if [ "$TP_SIZE" = "1" ]; then
    export MEM_FRACTION="${MEM_FRACTION:-0.90}"
else
    export MEM_FRACTION="${MEM_FRACTION:-0.60}"
fi
echo "[metrics] item=$ITEM gpus=$CUDA_VISIBLE_DEVICES tp=$TP_SIZE mem=$MEM_FRACTION waves=$WAVES out=$OUT"

# ---- server lifecycle -------------------------------------------------------
stop_server() {
    pkill -f "sglang (serve|launch_server) .*--port $PORT" 2>/dev/null || true
    for _ in $(seq 1 30); do
        pgrep -f "sglang (serve|launch_server) .*--port $PORT" >/dev/null 2>&1 || return 0
        sleep 1
    done
}

start_server() {
    local log="$1"; shift
    stop_server
    echo "[metrics] server: $*"
    env -u LD_LIBRARY_PATH MEMT_PYTHON="$PY" "$@" bash "$SCRIPT_DIR/start_nano.sh" >"$log" 2>&1 &
    local pid=$!
    for _ in $(seq 1 300); do
        if curl -fsS --max-time 2 "$URL/health" >/dev/null 2>&1; then
            echo "[metrics] ready ($log)"
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[metrics] server crashed; tail of $log" >&2
            tail -n 30 "$log" >&2
            return 1
        fi
        sleep 2
    done
    echo "[metrics] server timeout" >&2
    return 1
}
cleanup() { stop_server; }
trap cleanup EXIT

fresh() { rm -rf "$1"; }

# ---- M1/M3/M6/M7: first token, hit rate, stalls, throughput ----------------
measure_ttft() {
    local arms="${ARMS:-atomic chunked economic shadow}"
    local profile="${PROFILE:-main}"
    if [ "${SMOKE:-0}" = "1" ]; then profile=small; fi
    if [ "$profile" = "main" ]; then
        SESSIONS="${SESSIONS:-40}"
        bursts="${BURSTS:-6}"
    else
        SESSIONS="${SESSIONS:-8}"
        # The reduced profile has one heavy lane, so it can carry one burst.
        bursts="${BURSTS:-1}"
    fi
    # The report's own schedule. 40 sessions over 14 slots cannot drain this on
    # one card, and that is the point: every entry waits for a slot and the wait
    # is reported as a stall. Changing the arrivals here would remove the
    # pressure the four arms are being compared under.
    quiet_ms="${QUIET_MS:-3000}"
    heavy_ms="${HEAVY_MS:-350}"
    deferred_ms="${DEFERRED_MS:-900}"
    # Every session reserves a published slot, so the KV tiers have to be sized
    # for the working set the deployment actually holds: 14 resident sessions on
    # the GPU tier, the other 26 on the host tier. Undersizing either one turns
    # the run into a capacity exhaustion test instead of a policy comparison.
    local slots="${SLOTS:-14}"
    if [ "$slots" -gt "$SESSIONS" ]; then slots="$SESSIONS"; fi
    local base=(MEMT_MAX_SESSIONS="$SESSIONS" MEMT_MAX_INFLIGHT_COMMITS=2
                PREFILL_TOKENS=16384 MAX_RUNNING=8
                MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-131072}"
                MEMT_SLOT_POLICY=lazy MEMT_MAX_GPU_PUBLISHED_SLOTS="$slots"
                MEMT_MAX_HOST_STATE_BYTES="${HOST_BYTES:-4294967296}"
                MEMT_AUTO_EVICT=1)
    for arm in $arms; do
        local dir="$OUT/ttft/$arm" log="$OUT/logs/ttft-$arm.log"
        case "$arm" in
            atomic)    envs=("${base[@]}" CHUNKED_PREFILL_SIZE=-1
                            MEMT_POLICY=lru MEMT_SHADOW_KV=0) ;;
            chunked)   envs=("${base[@]}" CHUNKED_PREFILL_SIZE=1024
                            MEMT_POLICY=lru MEMT_SHADOW_KV=0) ;;
            economic)  envs=("${base[@]}" CHUNKED_PREFILL_SIZE=1024
                            MEMT_POLICY=economic MEMT_SHADOW_KV=0) ;;
            shadow)    envs=("${base[@]}" CHUNKED_PREFILL_SIZE=1024
                            MEMT_POLICY=economic
                            MEMT_SHADOW_KV=1 MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS=30
                            MEMT_SHADOW_KV_BOOTSTRAP_REUSE=0.5
                            MEMT_SHADOW_KV_OBSERVE_WINDOW=1
                            MEMT_SHADOW_KV_EXPLORE_GPU_MS=60000) ;;
            *) echo "unknown arm $arm" >&2; return 1 ;;
        esac
        start_server "$log" "${envs[@]}"
        fresh "$dir"; mkdir -p "$dir"
        "$PY" python/bench.py probe --url "$URL" --trace "$TRACE_ROOT/nano500" --out "$dir/probe" \
            || echo "[metrics] probe failed for $arm (continuing)"
        "$PY" python/bench.py run --url "$URL" --trace "$TRACE_ROOT/nano5000" --profile "$profile" \
            --waves "$WAVES" --bursts "$bursts" --burst-tokens "${BURST_TOKENS:-8192}" \
            --quiet-ms "$quiet_ms" --heavy-ms "$heavy_ms" --deferred-ms "$deferred_ms" \
            --output-tokens 64 --label "$arm" --out "$dir/run"
    done
    echo "[metrics] ttft done: $OUT/ttft"
}

# ---- M4: recovery cost ------------------------------------------------------
# A lazy published slot with a host tier must restore before serving, so the
# queries that start non-resident are the ones paying recovery. The baseline
# keeps every session resident, which bounds what recovery can cost.
measure_recovery() {
    local arms="${ARMS:-sticky lazy}"
    local profile="${PROFILE:-main}"
    if [ "${SMOKE:-0}" = "1" ]; then profile=small; fi
    if [ "$profile" = "main" ]; then SESSIONS="${SESSIONS:-40}"; else SESSIONS="${SESSIONS:-8}"; fi
    local slots="${SLOTS:-14}"
    if [ "$slots" -gt "$SESSIONS" ]; then slots="$SESSIONS"; fi
    for arm in $arms; do
        local dir="$OUT/recovery/$arm" log="$OUT/logs/recovery-$arm.log"
        case "$arm" in
            sticky) envs=(MEMT_SLOT_POLICY=baseline MEMT_POLICY=economic
                          CHUNKED_PREFILL_SIZE=1024 MEMT_SHADOW_KV=0) ;;
            lazy)   envs=(MEMT_SLOT_POLICY=lazy MEMT_MAX_GPU_PUBLISHED_SLOTS="$slots"
                          MEMT_MAX_HOST_STATE_BYTES="${HOST_BYTES:-4294967296}"
                          MEMT_AUTO_EVICT=1 MEMT_POLICY=economic
                          CHUNKED_PREFILL_SIZE=1024 MEMT_SHADOW_KV=0) ;;
            *) echo "unknown arm $arm" >&2; return 1 ;;
        esac
        start_server "$log" MEMT_MAX_SESSIONS="$SESSIONS" \
            MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-131072}" \
            PREFILL_TOKENS=16384 MAX_RUNNING=8 "${envs[@]}"
        fresh "$dir"; mkdir -p "$dir"
        "$PY" python/bench.py run --url "$URL" --trace "$TRACE_ROOT/nano5000" --profile "$profile" \
            --waves "$WAVES" --output-tokens 64 --label "$arm" --out "$dir/run" \
            --measure-recovery
    done
    echo "[metrics] recovery done: $OUT/recovery"
}

# ---- M9: accuracy -----------------------------------------------------------
measure_quality() {
    local modes="${MODES:-atomic 1024 512 256 128 shadow-256}"
    for mode in $modes; do
        local dir="$OUT/quality/$mode" log="$OUT/logs/quality-$mode.log"
        case "$mode" in
            atomic)     envs=(CHUNKED_PREFILL_SIZE=-1 MEMT_SHADOW_KV=0) ;;
            shadow-*)   envs=(CHUNKED_PREFILL_SIZE="${mode#shadow-}" MEMT_SHADOW_KV=1
                              MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS=30
                              MEMT_SHADOW_KV_OBSERVE_WINDOW=1) ;;
            *)          envs=(CHUNKED_PREFILL_SIZE="$mode" MEMT_SHADOW_KV=0) ;;
        esac
        start_server "$log" MEMT_MAX_SESSIONS="${SESSIONS:-8}" "${envs[@]}"
        fresh "$dir"; mkdir -p "$dir"
        "$PY" python/bench.py quality --url "$URL" --trace "$TRACE_ROOT/nano500" \
            --limit "${QUALITY_LIMIT:-0}" --label "$mode" --out "$dir/run"
    done
    echo "[metrics] quality done: $OUT/quality"
}

# ---- M10: block size / commit depth Pareto ---------------------------------
measure_chunks() {
    local base=(MEMT_MAX_SESSIONS=8 MEMT_POLICY=lru MEMT_SLOT_POLICY=baseline MEMT_SHADOW_KV=0)
    for block in -1 64 128 256 512 1024; do
        for depth in 1 2; do
            if [ "$block" = "-1" ] && [ "$depth" = "2" ]; then continue; fi
            local arm="b${block}_d${depth}"
            local dir="$OUT/chunks/$arm" log="$OUT/logs/chunks-$arm.log"
            start_server "$log" "${base[@]}" CHUNKED_PREFILL_SIZE="$block" \
                MEMT_MAX_INFLIGHT_COMMITS="$depth"
            fresh "$dir"; mkdir -p "$dir"
            "$PY" python/bench.py run --url "$URL" --trace "$TRACE_ROOT/nano5000" --profile main \
                --waves "${WAVES:-2}" --bursts "${BURSTS:-6}" \
                --burst-tokens "${BURST_TOKENS:-12288}" --output-tokens 64 \
                --label "$arm" --out "$dir/run"
        done
    done
    echo "[metrics] chunks done: $OUT/chunks"
}

# ---- M2/M11: shadow first query and publish latency ------------------------
measure_shadow() {
    local arms="${ARMS:-off always cost-aware-old cost-aware-selfcal cost-aware-nohint}"
    for arm in $arms; do
        local dir="$OUT/shadow/$arm" log="$OUT/logs/shadow-$arm.log"
        case "$arm" in
            off) envs=(MEMT_SHADOW_KV=0) ;;
            always) envs=(MEMT_SHADOW_KV=1 MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS=1000
                          MEMT_SHADOW_KV_BOOTSTRAP_REUSE=1.0
                          MEMT_SHADOW_KV_MIN_PREFIX_TOKENS=1
                          MEMT_SHADOW_KV_SIM_WINDOW_MS=5000) ;;
            cost-aware-old) envs=(MEMT_SHADOW_KV=1 MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS=30
                          MEMT_SHADOW_KV_BOOTSTRAP_REUSE=0.5) ;;
            cost-aware-selfcal) envs=(MEMT_SHADOW_KV=1 MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS=30
                          MEMT_SHADOW_KV_BOOTSTRAP_REUSE=0.5
                          MEMT_SHADOW_KV_OBSERVE_WINDOW=1
                          MEMT_SHADOW_KV_EXPLORE_GPU_MS=60000) ;;
            cost-aware-nohint) envs=(MEMT_SHADOW_KV=1 MEMT_SHADOW_KV_OBSERVE_WINDOW=1) ;;
            *) echo "unknown arm $arm" >&2; return 1 ;;
        esac
        start_server "$log" MEMT_MAX_SESSIONS=6 "${envs[@]}"
        fresh "$dir"; mkdir -p "$dir"
        "$PY" python/shadow_e5_lab.py --url "$URL" --label "$arm" --out "$dir" \
            --model "$MODEL" --sessions "${SHADOW_SESSIONS:-3}" \
            --turns "${SHADOW_TURNS:-40}" --windows 0,400,1200
    done
    echo "[metrics] shadow done: $OUT/shadow"
}

case "$ITEM" in
    ttft)     measure_ttft ;;
    recovery) measure_recovery ;;
    quality)  measure_quality ;;
    chunks)   measure_chunks ;;
    shadow)   measure_shadow ;;
    all)      measure_quality; measure_chunks; measure_ttft; measure_recovery; measure_shadow ;;
    *) echo "usage: measure_metrics.sh {ttft|recovery|quality|chunks|shadow|all}" >&2; exit 2 ;;
esac

echo "[metrics] finished: $OUT"
echo "[metrics] summarize: $PY python/metric_table.py $OUT"
