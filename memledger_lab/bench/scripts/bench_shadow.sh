#!/usr/bin/env bash
# ==============================================================================
# MemT Shadow KV Unified Benchmark Suite
# ==============================================================================
# 
# Usage:
#   bash bench_shadow.sh [mode] [label] [options...]
#
# Modes:
#   preempt     - §5.2 Shadow KV Preemption / Chunking experiment (shadow_preempt.py)
#   e5          - §5.3 Cost Model Verification (shadow_e5_lab.py)
#   dataset     - Dataset Replay (nano500/nano5000) using pipeline.py
#   basic       - End-to-end Shadow KV vs Baseline (shadow_lab.py)
#
# Hyperparameters (Override via ENV):
#   MEMT_SHADOW_KV / MEMT_SHADOW_KV_CHUNK_TOKENS
#   MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS / MEMT_SHADOW_KV_BOOTSTRAP_REUSE
#   MEMT_SHADOW_KV_SIM_WINDOW_MS / MEMT_SHADOW_KV_SIM_REUSE
#   EPISODES / HISTORY / WINDOWS / COLLIDE_EVERY
#   GPUS / TP_SIZE / MEM_FRACTION
#
# Example:
#   COLLIDE_EVERY=1 bash bench_shadow.sh preempt my-test
# ==============================================================================

set -eu

# ---- Paths and Tools ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

PY="${SHADOW_PY:-$SCRIPT_DIR/../../../.venvs/memtsglang/bin/python}"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
TRACE_ROOT="${MEMT_TRACE_ROOT:-$PROJECT_ROOT/dataset/traces}"
MODEL="${MEMT_MODEL:-$PROJECT_ROOT/models/MemT-1.0-Nano}"
RUN_ROOT="${MEMT_RUN_ROOT:-$PROJECT_ROOT/experiment-runs}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

# ---- Default Experiment Config ----
MODE="${1:-preempt}"
LABEL="${2:-$TIMESTAMP}"
PORT="${MEMT_PORT:-30000}"
URL="${MEMT_URL:-http://127.0.0.1:$PORT}"
EPISODES="${EPISODES:-24}"
SESSIONS="${SESSIONS:-3}"
TURNS="${TURNS:-40}"
QUERIES_PER_PUBLISH="${QUERIES_PER_PUBLISH:-1}"
QUERY_ARGS=()
if [[ "${QUERY_HISTORY_ONLY:-0}" == "1" ]]; then
    QUERY_ARGS+=(--query-history-only)
fi
if [[ "${TOP_LOGPROBS_NUM:-0}" -gt 0 ]]; then
    QUERY_ARGS+=(--top-logprobs-num "$TOP_LOGPROBS_NUM")
fi
HISTORY="${HISTORY:-8192}"
WINDOWS="${WINDOWS:-0,400,1200}"
COLLIDE_EVERY="${COLLIDE_EVERY:-3}"
AUDIT_TOKEN="${MEMT_AUDIT_TOKEN:-memt-acceptance}"
export MEMT_AUDIT_TOKEN="$AUDIT_TOKEN"

# ---- Output Management ----
OUT="$RUN_ROOT/$MODE/$LABEL"
mkdir -p "$OUT/logs"

# ---- GPU Auto-Detection ----
pick_gpus() {
    "$PY" - <<'PY'
import sys, torch
# Headroom requirements from start_nano.sh
pair_need, single_need = 55.0, 75.0
free = [torch.cuda.mem_get_info(i)[0] / 2**30 for i in range(torch.cuda.device_count())]
pair = [i for i, value in enumerate(free) if value >= pair_need][:2]
if len(pair) == 2:
    print(f"{pair[0]},{pair[1]} 2")
    sys.exit(0)
single = [i for i, value in enumerate(free) if value >= single_need][:1]
if single:
    print(f"{single[0]} 1")
    sys.exit(0)
sys.exit(f"Insufficient GPU memory: {[round(v) for v in free]}")
PY
}

if [ -z "${GPUS:-}" ]; then
    GPUS="$(pick_gpus)"
fi
read -r DEVICES TP <<<"$GPUS"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$DEVICES}"
export TP_SIZE="${TP_SIZE:-$TP}"

# ---- Server Lifecycle ----
stop_server() {
    pkill -f "sglang (serve|launch_server) .*--port $PORT" 2>/dev/null || true
    for _ in $(seq 1 30); do
        pgrep -f "sglang (serve|launch_server) .*--port $PORT" >/dev/null 2>&1 || return 0
        sleep 1
    done
    return 0
}

start_server() {
    local log="$1"
    shift
    stop_server
    
    echo "----------------------------------------------------------------------"
    echo "[bench] Starting server with config:"
    printenv | grep "MEMT_" | sort
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES TP_SIZE=$TP_SIZE"
    echo "----------------------------------------------------------------------"
    
    env -u LD_LIBRARY_PATH MEMT_PYTHON="$PY" "$@" bash "$SCRIPT_DIR/start_nano.sh" >"$log" 2>&1 &
    local pid=$!
    
    for _ in $(seq 1 300); do
        if curl -fsS --max-time 2 "$URL/health" >/dev/null 2>&1; then
            echo "[bench] Server ready (pid: $pid, log: $log)"
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "[bench] Server crashed; see $log" >&2
            tail -n 20 "$log" >&2
            return 1
        fi
        sleep 2
    done
    echo "[bench] Server timeout" >&2
    return 1
}

cleanup() { stop_server; }
trap cleanup EXIT INT TERM

# ---- Arm Execution ----
run_arm() {
    local arm_label="$1"
    local arm_dir="$OUT/$arm_label"
    shift
    
    start_server "$OUT/logs/$arm_label.log" "$@"
    
    echo "[bench] Running client: $MODE ($arm_label)"
    case "$MODE" in
        preempt)
            local extra=()
            if [ -n "${BASELINE:-}" ]; then extra=(--baseline "$BASELINE"); fi
            "$PY" python/shadow_lab.py preempt run --url "$URL" --label "$arm_label" \
                --out "$arm_dir" --episodes "$EPISODES" --history-tokens "$HISTORY" \
                --windows "$WINDOWS" --collide-every "$COLLIDE_EVERY" \
                "${extra[@]}"
            if [ "$arm_label" = "off" ]; then BASELINE="$arm_dir"; fi
            ;;
        e5)
            "$PY" python/shadow_lab.py e5 --url "$URL" --label "$arm_label" --out "$arm_dir" \
                --model "$MODEL" --sessions "$SESSIONS" --turns "$TURNS" --windows "$WINDOWS" \
                --queries-per-publish "$QUERIES_PER_PUBLISH" "${QUERY_ARGS[@]}"
            ;;
        basic)
            "$PY" python/shadow_lab.py basic run --url "$URL" --label "$arm_label" --out "$arm_dir" \
                --episodes "$EPISODES" --history-tokens "$HISTORY" --windows "$WINDOWS"
            ;;
        dataset)
            local trace_name="${TRACE_NAME:-nano500}"
            "$PY" ../pipeline.py run --url "$URL" --trace "$TRACE_ROOT/$trace_name" \
                --out "$arm_dir" --label "$arm_label" --waves 1 --profile small
            ;;
    esac
}

# ---- Matrix Definitions ----
echo "======================================================================"
echo "  MemT Shadow KV Benchmark: $MODE ($LABEL)"
echo "  Output: $OUT"
echo "======================================================================"

case "$MODE" in
    preempt)
        run_arm off MEMT_SHADOW_KV=0
        run_arm warm-unchunked MEMT_SHADOW_KV=1 MEMT_SHADOW_KV_CHUNK_TOKENS=0 \
            MEMT_SHADOW_KV_SIM_REUSE=1 MEMT_SHADOW_KV_SIM_WINDOW_MS=1200
        run_arm warm-chunked MEMT_SHADOW_KV=1 MEMT_SHADOW_KV_CHUNK_TOKENS=1024 \
            MEMT_SHADOW_KV_SIM_REUSE=1 MEMT_SHADOW_KV_SIM_WINDOW_MS=1200
        
        "$PY" python/shadow_lab.py preempt compare \
            --runs "off=$OUT/off" "warm-unchunked=$OUT/warm-unchunked" "warm-chunked=$OUT/warm-chunked" \
            --out "$OUT/summary.json"
        ;;
    e5)
        for arm in ${E5_ARMS:-off always cost-aware}; do
            case "$arm" in
                off)
                    run_arm off MEMT_SHADOW_KV=0
                    ;;
                always)
                    run_arm always MEMT_SHADOW_KV=1 \
                        MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS=1000 \
                        MEMT_SHADOW_KV_BOOTSTRAP_REUSE=1.0 \
                        MEMT_SHADOW_KV_MIN_PREFIX_TOKENS=1 \
                        MEMT_SHADOW_KV_SIM_WINDOW_MS=5000
                    ;;
                cost-aware)
                    run_arm cost-aware MEMT_SHADOW_KV=1 \
                        MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS=30 \
                        MEMT_SHADOW_KV_BOOTSTRAP_REUSE=0.5
                    ;;
                *)
                    echo "Unknown E5 arm: $arm" >&2
                    exit 1
                    ;;
            esac
        done
        if [ -f "$OUT/off/episodes.jsonl" ] && [ -f "$OUT/always/episodes.jsonl" ]; then
            "$PY" python/shadow_lab.py e5 \
                --compare-off "$OUT/off" --compare-always "$OUT/always" \
                --compare-out "$OUT/paired-roi.json"
        fi
        ;;
    basic)
        run_arm shadow-off MEMT_SHADOW_KV=0
        run_arm shadow-on MEMT_SHADOW_KV=1
        
        "$PY" python/shadow_lab.py report --off "$OUT/shadow-off" --on "$OUT/shadow-on" \
            --out "$OUT/report.html"
        ;;
    dataset)
        # Run standard trace-based audit
        run_arm off MEMT_SHADOW_KV=0
        run_arm on MEMT_SHADOW_KV=1
        ;;
esac

echo "======================================================================"
echo "  Finished: $OUT"
echo "======================================================================"
