#!/usr/bin/env bash
# Matrix experiment for Shadow KV cost model verification (§5.3)

set -eu
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SHADOW_PY:-$SCRIPT_DIR/../../../.venvs/memtsglang/bin/python}"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
MODEL="${MEMT_MODEL:-$PROJECT_ROOT/models/MemT-1.0-Nano}"
OUT="${MEMT_OUT:-$PROJECT_ROOT/experiment-runs/e5/$(date +%Y%m%d_%H%M%S)}"
URL="http://127.0.0.1:30000"
AUDIT_TOKEN="memt-acceptance"

mkdir -p "$OUT/logs"

stop_server() {
    pkill -f "sglang.launch_server .*--port 30000" || true
    sleep 2
}

start_server() {
    local log="$1"
    shift
    stop_server
    env "$@" MEMT_AUDIT_TOKEN="$AUDIT_TOKEN" \
        bash "$SCRIPT_DIR/start_nano.sh" >"$log" 2>&1 &
    
    # Wait for healthy
    for _ in $(seq 1 300); do
        if curl -fsS --max-time 2 "$URL/health" >/dev/null 2>&1; then
            echo "[e5] server up ($*; log: $log)"
            return 0
        fi
        sleep 1
    done
    echo "server timeout; see $log" >&2
    return 1
}

run_arm() {
    local label="$1"
    shift
    start_server "$OUT/logs/$label.log" "$@"
    echo "[e5] running client: $label"
    "$PY" python/shadow_e5_lab.py --url "$URL" --label "$label" --out "$OUT/$label" \
        --model "$MODEL" --sessions 3 --turns 40 --windows 0,400,1200
}

trap stop_server EXIT

# 1. Baseline: Shadow Off
run_arm off MEMT_SHADOW_KV=0

# 2. Experiment: Always Warm (Force admission)
run_arm always MEMT_SHADOW_KV=1 \
    MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS=1000 \
    MEMT_SHADOW_KV_BOOTSTRAP_REUSE=1.0 \
    MEMT_SHADOW_KV_MIN_PREFIX_TOKENS=0 \
    MEMT_SHADOW_KV_SIM_WINDOW_MS=5000

# 3. Experiment: Cost-aware (Bootstrap)
run_arm cost-aware MEMT_SHADOW_KV=1 \
    MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS=30 \
    MEMT_SHADOW_KV_BOOTSTRAP_REUSE=0.5

echo "Done. Results in $OUT"
