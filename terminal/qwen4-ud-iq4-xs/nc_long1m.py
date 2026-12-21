#!/usr/bin/env python3
"""1M-context probe for NemoChonk (ctx 1048576, q8_0 KV): ratio calibration,
a 262K speed point, then one ~1.02M request carrying prefill + decode + the
retrieval quality needles (10/50/90% depth, blue-door check, story)."""
import json
import re
import time
import uuid

import requests

URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "nemochonk-compact"
FOX = "The quick brown fox jumps over the lazy dog. "
QUESTION = ("Read the text above. Then answer in this order:\n"
            "1. List the three secret codes in the order they appear in the text.\n"
            "2. State the secret code for the blue door, or write 'blue: not mentioned' if the text does not give one.\n"
            "3. Write a 120-word story that uses all three codes.")
CODES = [("red", "QZ-7419"), ("green", "MK-2853"), ("gold", "VX-9164")]


def ask(prompt, max_tokens):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": False}
    t0 = time.time()
    r = requests.post(URL, json=body, timeout=7200)
    r.raise_for_status()
    d = r.json()
    ch = (d.get("choices") or [{}])[0]
    msg = ((ch.get("message") or {}).get("content") or "")
    think = ((ch.get("message") or {}).get("reasoning_content") or "")
    return msg, think, d.get("timings") or {}, time.time() - t0


def line(tag, t, wall, extra=""):
    print(f"{tag:16s} prompt {t.get('prompt_n')} @ {t.get('prompt_per_second')} "
          f"({float(t.get('prompt_ms') or 0)/1000:.1f}s) | decode {t.get('predicted_n')} "
          f"@ {t.get('predicted_per_second')} | wall {wall:.0f}s {extra}", flush=True)


def grade(content):
    low = content.lower()
    idx = [content.find(c) for _, c in CODES]
    order_ok = all(i >= 0 for i in idx) and idx == sorted(idx)
    blue_code = re.search(r"blue\D{0,40}([A-Z]{2}-\d{4})", content, re.I) is not None
    no_blue = any(s in low for s in ("not mentioned", "no code", "does not", "not given", "no secret"))
    words = len(re.findall(r"[A-Za-z0-9'-]+", content))
    return dict(codes_order_ok=order_ok, blue_hallucinated=blue_code,
                blue_ok=(not blue_code) and no_blue, words=words)


def build(target_tokens, ratio, nonce_prefix):
    nonce = nonce_prefix % uuid.uuid4().hex
    chars = int(target_tokens / ratio)
    reps = max(1, (chars - len(nonce)) // len(FOX))
    return nonce + FOX * reps, reps


def main():
    probe = "Unique probe %s. " % uuid.uuid4().hex + FOX * 4000
    _, _, t, _ = ask(probe, 1)
    ratio = (t.get("prompt_n") or 0) / len(probe)
    print(f"ratio {ratio:.4f} tok/char (probe {t.get('prompt_n')} tok)", flush=True)

    # 262K speed point
    text, _ = build(262_144, ratio, "Unique long speed probe %s. ")
    _, _, t, wall = ask(text + "\n\nWrite a short paragraph about space.", 256)
    line("262K speed", t, wall)

    # ~1.02M: needles at 10/50/90% + question, one request does all
    nonce = "Unique long quality probe %s. " % uuid.uuid4().hex
    target = 1_020_000
    chars = int(target / ratio)
    reps = max(1, (chars - len(nonce)) // len(FOX))
    positions = [int(reps * f) for f in (0.1, 0.5, 0.9)]
    parts, cursor = [], 0
    for (name, code), pos in zip(CODES, positions):
        parts.append(FOX * (pos - cursor))
        parts.append(f" A note in the margin says: the secret code for the {name} door is {code}. ")
        cursor = pos
    parts.append(FOX * (reps - cursor))
    text = nonce + "".join(parts) + "\n\n" + QUESTION
    msg, think, t, wall = ask(text, 1024)
    line("1.02M + quality", t, wall)
    v = grade(msg)
    print("verdict:", json.dumps(v, ensure_ascii=False), flush=True)
    print("answer:", (msg or think)[:1200].replace("\n", " | "), flush=True)
    json.dump({"model": MODEL, "prompt_n": t.get("prompt_n"), "timings": t,
               "verdict": v, "content": msg, "thinking_head": think[:500]},
              open("/mnt/lm/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs/long-context-results/nc-1m-quality.json", "w"),
              indent=2, ensure_ascii=False)
    print("written long-context-results/nc-1m-quality.json", flush=True)


if __name__ == "__main__":
    main()
