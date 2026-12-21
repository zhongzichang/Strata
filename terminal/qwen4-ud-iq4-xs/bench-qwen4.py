import json
import sys
import time
import uuid

import requests

URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "qwen4-35b-a3b-ud-iq4_xs"
try:
    KEY = open("/home/zzc/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs/run/api-key.txt", encoding="utf-8").read().strip()
except OSError:
    KEY = ""
HEADERS = {"Authorization": f"Bearer {KEY}"} if KEY else {}


def ask(content, max_tokens=128, temperature=0.0):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": "off",
        "stream": False,
    }
    t0 = time.time()
    r = requests.post(URL, json=body, headers=HEADERS, timeout=1800)
    wall = time.time() - t0
    r.raise_for_status()
    data = r.json()
    timing = data.get("timings") or {}
    msg = data["choices"][0]["message"].get("content") or ""
    print(f"wall {wall:7.2f}s  prompt {timing.get('prompt_n')} tok @ {timing.get('prompt_per_second')} tok/s"
          f"  decode {timing.get('predicted_n')} tok @ {timing.get('predicted_per_second')} tok/s"
          f"  cache_n {timing.get('cache_n')}  drafts {timing.get('draft_n')}/{timing.get('draft_n_accepted')}")
    print("  answer head:", msg[:90].replace("\n", " "))
    return timing


base = ("The quick brown fox jumps over the lazy dog. " * 8).strip()
prompt4k = ("Measure this prompt. " + (base + " ") * 45)
prompt16k = ("Measure this other prompt. " + (base + " ") * 180)

print("== warm-up ==")
ask("Say hello in one short sentence.", 32)
print("== short chat, greedy ==")
ask("Explain what a mixture-of-experts model is, briefly.", 128)
print("== short chat, temp 0.7 ==")
ask("Explain what a mixture-of-experts model is, briefly.", 128, 0.7)
print("== 4K prompt, 4 new tokens ==")
ask(prompt4k, 4)
print("== 16K prompt, 4 new tokens ==")
ask(prompt16k, 4)
print("== done ==")
