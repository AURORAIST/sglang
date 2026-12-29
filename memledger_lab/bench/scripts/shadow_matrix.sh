#!/usr/bin/env bash
# Matrix experiment for Shadow KV publish-window (§5.1)

set -eu
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SHADOW_PY:-$SCRIPT_DIR/../../../.venvs/memtsglang/bin/python}"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
MODEL="${MEMT_MODEL:-$PROJECT_ROOT/models/MemT-1.0-Nano}"
OUT="${MEMT_OUT:-$PROJECT_ROOT/experiment-runs/shadow/$(date +%Y%m%d_%H%M%S)}"
URL="http://127.0.0.1:30000"
AUDIT_TOKEN="memt-acceptance"

# Experiment parameters
EPISODES=24
HISTORY=8192
WINDOWS=0,400,1200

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
            echo "[shadow] server up ($*; log: $log)"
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
    echo "[shadow] running client: $label"
    "$PY" python/shadow_lab.py basic run --url "$URL" --label "$label" --out "$OUT/$label" \
        --episodes "$EPISODES" --history-tokens "$HISTORY" --windows "$WINDOWS"
}

trap stop_server EXIT

# 1. Baseline: No Shadow KV
run_arm shadow-off MEMT_SHADOW_KV=0

# 2. Experiment: Shadow KV On
run_arm shadow-on MEMT_SHADOW_KV=1

# Generate Report
"$PY" python/shadow_lab.py report --off "$OUT/shadow-off" --on "$OUT/shadow-on" \
    --out "$OUT/report.html"

echo "Done. Results in $OUT"
