#!/bin/sh
# Stop the Qwen4-35B-A3B Strata server and its engine.
set -u

WORK=$(cd "$(dirname "$0")" && pwd)
TERMINAL=$(cd "$WORK/.." && pwd)
PY="$TERMINAL/.venv/bin/python"
READY="$WORK/run/ready.json"
PIDFILE="$WORK/run/server.pid"

pid=""
if [ -f "$READY" ]; then
    pid=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1])).get("pid",""))' "$READY" 2>/dev/null || true)
fi
if [ -z "$pid" ] && [ -f "$PIDFILE" ]; then
    pid=$(cat "$PIDFILE" 2>/dev/null || true)
fi

if [ -n "$pid" ]; then
    echo "stopping server pid $pid ..."
    kill "$pid" 2>/dev/null || true
else
    echo "no server pid found; checking for a leftover engine ..."
fi

i=0
while [ "$i" -lt 30 ]; do
    curl -sf --max-time 1 http://127.0.0.1:8080/health >/dev/null 2>&1 || break
    sleep 1
    i=$((i + 1))
done

# Leftover engine of this build (anchored: never matches a shell command line).
pkill -f '^/home/zzc/projs/Niko1221/Strata/terminal/engine/strata-qwen4-gguf --serve' 2>/dev/null || true
pkill -f '^/home/zzc/projs/Niko1221/Strata/build-hip-q4lite/strata --serve' 2>/dev/null || true
rm -f "$READY" "$PIDFILE"
echo "stopped"
