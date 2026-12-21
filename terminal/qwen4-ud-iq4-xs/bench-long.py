#!/usr/bin/env python3
"""Long-context probe for the Qwen4 strаta server.

Usage: bench-long.py [target_tokens] [max_new_tokens]
Builds ~target_tokens of text with the model's own tokenizer, sends it to
/v1/chat/completions and prints the engine timings. The API key is read from
run/api-key.txt (never printed).
"""
import json
import os
import sys
import time
import uuid

import requests

WORK = "/home/zzc/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs"
TOOLS = "/home/zzc/projs/Niko1221/Strata/terminal/tools"
TRUNK = "/home/zzc/projs/Niko1221/Strata-data/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf"
URL = os.environ.get("BENCH_URL", "http://127.0.0.1:8080/v1/chat/completions")
MODEL = os.environ.get("BENCH_MODEL", "qwen4-35b-a3b-ud-iq4_xs")

target = int(sys.argv[1]) if len(sys.argv) > 1 else 240_000
max_new = int(sys.argv[2]) if len(sys.argv) > 2 else 4

sys.path.insert(0, TOOLS)
from strata_tokenizer import Tokenizer  # noqa: E402

tok = Tokenizer.from_gguf(TRUNK)
base = "The quick brown fox jumps over the lazy dog. "
base_tokens = len(tok.encode(base))
reps = max(1, target // base_tokens)
text = "Unique long-context probe %s. " % uuid.uuid4().hex + base * reps
prompt_tokens = len(tok.encode(text))
print(f"built ~{prompt_tokens:,} prompt tokens ({reps:,} repetitions)")

key = open(f"{WORK}/run/api-key.txt", encoding="utf-8").read().strip()
body = {
    "model": MODEL,
    "messages": [{"role": "user", "content": text + "\n\nWrite a short paragraph about space."}],
    "max_tokens": max_new,
    "temperature": 0,
    "reasoning_effort": "off",
    "stream": False,
}
t0 = time.time()
r = requests.post(URL, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=1800)
wall = time.time() - t0
print("HTTP", r.status_code, "wall %.1fs" % wall)
data = r.json()
if "choices" not in data:
    print(json.dumps(data, ensure_ascii=False)[:800])
    sys.exit(1)
timing = data.get("timings") or {}
print("answer:", (data["choices"][0]["message"].get("content") or "").strip()[:120])
print("prompt:", timing.get("prompt_n"), "tok @", timing.get("prompt_per_second"), "tok/s",
      f"({float(timing.get('prompt_ms', 0)) / 1000:.1f}s)")
print("decode:", timing.get("predicted_n"), "tok @", timing.get("predicted_per_second"), "tok/s")
print("drafts:", timing.get("draft_n"), "accepted:", timing.get("draft_n_accepted"))
