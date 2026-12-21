#!/bin/sh
# Start the Qwen4-35B-A3B Strata server (HIP, RX 7900 XTX).
# Usage: ./start-qwen4.sh [config.json]
#   no argument: terminal/strata-qwen4-35b-a3b-ud-iq4-xs.json (UD-IQ4_XS 4.0bpw,
#                金标 KL0.0207——找 bug/写码的保真度首选; 256K, kv-resident, spec3, mtp-q4 head)
#   其他配置例: terminal/strata-gsq-rco-q3k.json (Q3_K, 显存余量大),
#                terminal/strata-gsq-rco-iq3xxs-pleq8.json (最快), strata-gsq-rco-q3kxl.json (K系最高保真)
set -eu

WORK=$(cd "$(dirname "$0")" && pwd)
TERMINAL=$(cd "$WORK/.." && pwd)
PY="$TERMINAL/.venv/bin/python"
CFG=${1:-"$TERMINAL/strata-qwen4-35b-a3b-ud-iq4-xs.json"}
# absolute: the server is started from $ROOT below
CFG=$(readlink -f "$CFG" 2>/dev/null || printf '%s' "$CFG")
READY="$WORK/run/ready.json"
SERVE_LOG="$WORK/logs/serve.out"
mkdir -p "$WORK/run" "$WORK/logs"

port=$("$PY" -c 'import json,sys;print(int(json.load(open(sys.argv[1])).get("port",8080)))' "$CFG")
# The API key lives in the run config's "api_key" (a string, or a list of keys).
api_key=$("$PY" -c 'import json,sys;v=json.load(open(sys.argv[1])).get("api_key","");print(v if isinstance(v,str) else (",".join(str(x) for x in v) if isinstance(v,list) else ""))' "$CFG")

if curl -sf --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    echo "already running on http://127.0.0.1:$port"
    exit 0
fi

rm -f "$READY"
cd "$TERMINAL"
# Build the server arguments. A key in the config is passed explicitly (so the config
# wins over any ambient $STRATA_API_KEY); with no key, the environment key is cleared
# and --no-api-key is passed, so this local server really has none.
set -- --engine strata --config "$CFG" --port "$port" --ready-file "$READY"
if [ -n "$api_key" ]; then
    set -- "$@" --api-key "$api_key"
else
    unset STRATA_API_KEY
    set -- "$@" --no-api-key
fi
# STRATA_OOMD_ROOM=0 keeps the model's page cache, so a restart loads in ~20 s
# instead of re-reading ~20 GB from the SSD (and it avoids the writeback stall).
STRATA_OOMD_ROOM=0 nohup "$PY" "$TERMINAL/serve/server.py" "$@" \
    >>"$SERVE_LOG" 2>&1 &
spid=$!
echo "$spid" >"$WORK/run/server.pid"
echo "starting (server pid $spid, config $CFG, $( [ -n "$api_key" ] && echo 'API key required' || echo 'no API key' )) ..."

i=0
while [ "$i" -lt 300 ]; do
    if curl -sf --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
        echo "READY: http://127.0.0.1:$port"
        echo "model: $("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1])).get("model_id",""))' "$READY" 2>/dev/null || true)"
        exit 0
    fi
    if ! kill -0 "$spid" 2>/dev/null; then
        echo "server exited during startup; last lines of $SERVE_LOG:" >&2
        tail -20 "$SERVE_LOG" >&2
        exit 1
    fi
    i=$((i + 1))
    sleep 1
done
echo "not ready after 300 s; see $SERVE_LOG and the engine log named in $CFG" >&2
exit 1
