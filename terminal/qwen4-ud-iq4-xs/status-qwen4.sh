#!/bin/sh
# Show the Qwen4-35B-A3B server state and the engine's key load-time lines.
set -u

WORK=$(cd "$(dirname "$0")" && pwd)
TERMINAL=$(cd "$WORK/.." && pwd)
PY="$TERMINAL/.venv/bin/python"
URL=${STRATA_URL:-http://127.0.0.1:8080}
HEALTH="$WORK/run/health.json"
LOGFILE="$TERMINAL/strata-qwen4-35b-a3b-ud-iq4-xs.log"

if curl -sf --max-time 3 "$URL/health" -o "$HEALTH" 2>/dev/null; then
    "$PY" - "$HEALTH" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("status : %s" % d.get("status"))
print("model  : %s" % d.get("model"))
print("family : %s  loaded=%s  context=%s" % (d.get("family"), d.get("loaded"), d.get("max_context")))
print("api key: %s" % ("required (Authorization: Bearer <key> or x-api-key: <key>)" if d.get("api_key") else "none"))
PY
    if [ -f "$WORK/run/ready.json" ]; then
        "$PY" - "$WORK/run/ready.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("server : pid %s on %s" % (d.get("pid"), d.get("api_url")))
PY
    fi
else
    echo "status : not running ($URL)"
fi

if [ -r /sys/class/drm/card0/device/mem_info_vram_used ]; then
    used=$(cat /sys/class/drm/card0/device/mem_info_vram_used)
    total=$(cat /sys/class/drm/card0/device/mem_info_vram_total)
    awk -v u="$used" -v t="$total" 'BEGIN{printf "VRAM   : %.1f / %.1f GiB used\n", u/1073741824, t/1073741824}'
fi

if [ -f "$LOGFILE" ]; then
    echo "--- engine (last load) ---"
    grep -E 'hipBLASLt tuning enabled|expert cache [0-9]+ slots|pre-filled|prompt chunk auto|mtp-q4|VRAM free with everything loaded' "$LOGFILE" | tail -8
fi
