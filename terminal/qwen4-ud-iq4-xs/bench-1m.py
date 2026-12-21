import json
import sys
import time
import requests
import random

# Arguments from command line: URL, MODEL, TARGET_TOKENS, MAX_NEW_TOKENS, TEMPERATURE
URL = sys.argv[1]
MODEL = sys.argv[2]
TARGET_TOKENS = int(sys.argv[3])
MAX_NEW_TOKENS = int(sys.argv[4])
TEMPERATURE = float(sys.argv[5])

# Attempt to get API key from the same place as the original script
try:
    KEY_PATH = "/home/zzc/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs/run/api-key.txt"
    with open(KEY_PATH, encoding="utf-8") as f:
        KEY = f.read().strip()
except OSError:
    KEY = ""
HEADERS = {"Authorization": f"Bearer {KEY}"} if KEY else {}

SECRET = "THE_SECRET_IS_GOLDEN_PINEAPPLE"

def ask(content, max_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE):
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
    return timing, msg

if __name__ == "__main__":
    if len(sys.argv) < 6:
        print("Usage: python3 bench-1m.py <URL> <MODEL> <TARGET_TOKENS> <MAX_NEW_TOKENS> <TEMPERATURE>")
        sys.exit(1)

    print(f"== Testing {TARGET_TOKENS} tokens context ==")

    # Construct the prompt
    # We want to be close to TARGET_TOKENS.
    # Let's use a simple base text.
    base_text = "The quick brown fox jumps over the lazy dog. "
    # Roughly 10 tokens per base_text.
    num_bases = (TARGET_TOKENS // 10) // 2

    print(f"Generating prompt with ~{num_bases * 20} base segments...")
    prompt_parts = []
    for _ in range(num_bases):
        prompt_parts.append(base_text)

    prompt_parts.append(SECRET)

    for _ in range(num_bases):
        prompt_parts.append(base_text)

    full_prompt = "".join(prompt_parts)

    # Add the instruction
    instruction = f"\n\nQuestion: What is the secret sentence? Answer only the sentence.\n"
    full_prompt += instruction

    print(f"Prompt size (chars): {len(full_prompt)}")
    print("Sending request...")

    result = ask(full_prompt)

    if result:
        timing, msg = result
        print("\n== Results ==")
        print(f"Secret found in answer: {SECRET in msg}")
        if SECRET in msg:
            print("SUCCESS: Secret retrieved correctly.")
        else:
            print("FAILURE: Secret NOT retrieved.")

        if timing.get('prompt_n') and timing.get('predicted_n'):
            print(f"Final prompt tokens: {timing['prompt_n']}")
            print(f"Final decode tokens: {timing['predicted_n']}")
    else:
        print("Request failed.")

    print("== done ==")
