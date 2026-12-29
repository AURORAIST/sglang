#!/usr/bin/env bash
# Matrix experiment for Shadow KV preemption and chunking (§5.2)

set -eu
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SHADOW_PY:-$SCRIPT_DIR/../../../.venvs/memtsglang/bin/python}"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
MODEL="${MEMT_MODEL:-$PROJECT_ROOT/models/MemT-1.0-Nano}"
OUT="${MEMT_OUT:-$PROJECT_ROOT/experiment-runs/preempt/$(date +%Y%m%d_%H%M%S)}"
URL="http://127.0.0.1:30000"
AUDIT_TOKEN="memt-acceptance"

# Experiment parameters
EPISODES=24
HISTORY=8192
WINDOWS=0,400,1200
COLLIDE_EVERY=3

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
            echo "[preempt] server up ($*; log: $log)"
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
    
    local extra=()
    if [ "$label" != "off" ]; then
        extra=(--baseline "$OUT/off")
    fi
    
    echo "[preempt] running client: $label"
    "$PY" python/shadow_lab.py preempt run --url "$URL" --label "$label" --out "$OUT/$label" \
        --episodes "$EPISODES" --history-tokens "$HISTORY" --windows "$WINDOWS" \
        --collide-every "$COLLIDE_EVERY" "${extra[@]}"
}

trap stop_server EXIT

# 1. Baseline: No Shadow KV
run_arm off MEMT_SHADOW_KV=0

# 2. Experiment: Shadow KV (Unchunked)
# Force preemption collisions with sim parameters
run_arm warm-unchunked MEMT_SHADOW_KV=1 MEMT_SHADOW_KV_CHUNK_TOKENS=0 \
    MEMT_SHADOW_KV_SIM_REUSE=1 MEMT_SHADOW_KV_SIM_WINDOW_MS=1200

# 3. Experiment: Shadow KV (Chunked 1024)
run_arm warm-chunked MEMT_SHADOW_KV=1 MEMT_SHADOW_KV_CHUNK_TOKENS=1024 \
    MEMT_SHADOW_KV_SIM_REUSE=1 MEMT_SHADOW_KV_SIM_WINDOW_MS=1200

# Generate Comparison
"$PY" python/shadow_lab.py preempt compare \
    --runs "off=$OUT/off" "warm-unchunked=$OUT/warm-unchunked" "warm-chunked=$OUT/warm-chunked" \
    --out "$OUT/summary.json"

echo "Done. Results in $OUT"
