import json
import sys
import time
import requests

# Arguments from command line: URL, MODEL, max_tokens, temperature
URL = sys.argv[1]
MODEL = sys.argv[2]
MAX_TOKENS = int(sys.argv[3])
TEMPERATURE = float(sys.argv[4])

# Attempt to get API key from the same place as the original script
try:
    KEY_PATH = "/home/zzc/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs/run/api-key.txt"
    with open(KEY_PATH, encoding="utf-8") as f:
        KEY = f.read().strip()
except OSError:
    KEY = ""
HEADERS = {"Authorization": f"Bearer {KEY}"} if KEY else {}

def ask(content, max_tokens=MAX_TOKENS, temperature=TEMPERATURE):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": "off",
        "stream": False,
    }
    t0 = time.time()
    try:
        r = requests.post(URL, json=body, headers=HEADERS, timeout=1800)
        r.raise_for_status()
    except Exception as e:
        print(f"Request failed: {e}")
        return None

    wall = time.time() - t0
    data = r.json()
    timing = data.get("timings") or {}
    msg = data["choices"][0]["message"].get("content") or ""

    print(f"wall {wall:7.2f}s  prompt {timing.get('prompt_n')} tok @ {timing.get('prompt_per_second', 0):.1f} tok/s"
          f"  decode {timing.get('predicted_n')} tok @ {timing.get('predicted_per_second', 0):.1f} tok/s"
          f"  cache_n {timing.get('cache_n')}  drafts {timing.get('draft_n')}/{timing.get('draft_n_accepted')}")
    print("  answer head:", msg[:90].replace("\n", " "))
    return timing

if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Usage: python3 bench-dflash2.py <URL> <MODEL> <MAX_TOKENS> <TEMPERATURE>")
        sys.exit(1)

    # Warm-up
    print("== warm-up ==")
    ask("Say hello in one short sentence.", 32)

    # Short chat
    print("== short chat, greedy ==")
    ask("Explain what a mixture-of-experts model is, briefly.", 128, 0.0)

    # Short chat, temp 0.7
    print("== short chat, temp 0.7 ==")
    ask("Explain what a mixture-of-experts model is, briefly.", 128, 0.7)

    # Test with a 4K prompt
    print("== 4K prompt, 4 new tokens ==")
    base = ("The quick brown fox jumps over the lazy dog. " * 8).strip()
    prompt4k = ("Measure this prompt. " + (base + " ") * 45)
    ask(prompt4k, 4)

    # Test with a 16K prompt
    print("== 16K prompt, 4 new tokens ==")
    prompt16k = ("Measure this other prompt. " + (base + " ") * 180)
    ask(prompt16k, 4)

    print("== done ==")
