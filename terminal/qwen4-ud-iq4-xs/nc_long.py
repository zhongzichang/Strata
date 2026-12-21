#!/usr/bin/env python3
"""Long-context probe for the NemoChonk server (Tekken tokenizer, thinking model, no API key).

Phase 0: probe a known char count to learn tokens/char (server counts, we build by chars).
Phase 1: prefill speed at ~60K and ~120K (ctx limit 131,072) with a decode sample.
Phase 2: retrieval quality at ~120K: three codes at 10/50/90% depth, blue-door
         no-answer check, story word count — same grading as the Qwen4 probe.
Greedy, unique nonce per request (no prefix-cache hits).
"""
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
    r = requests.post(URL, json=body, timeout=3600)
    r.raise_for_status()
    d = r.json()
    ch = (d.get("choices") or [{}])[0]
    msg = ((ch.get("message") or {}).get("content") or "")
    think = ((ch.get("message") or {}).get("reasoning_content") or "")
    return msg, think, d.get("timings") or {}, time.time() - t0


def line(tag, t, wall, extra=""):
    print(f"{tag:22s} prompt {t.get('prompt_n')} @ {t.get('prompt_per_second')} "
          f"({float(t.get('prompt_ms') or 0)/1000:.1f}s) | decode {t.get('predicted_n')} "
          f"@ {t.get('predicted_per_second')} | wall {wall:.1f}s {extra}", flush=True)


def grade(content):
    low = content.lower()
    idx = [content.find(c) for _, c in CODES]
    order_ok = all(i >= 0 for i in idx) and idx == sorted(idx)
    blue_code = re.search(r"blue\D{0,40}([A-Z]{2}-\d{4})", content, re.I) is not None
    no_blue = any(s in low for s in ("not mentioned", "no code", "does not", "not given", "no secret"))
    words = len(re.findall(r"[A-Za-z0-9'-]+", content))
    return dict(codes_order_ok=order_ok, blue_hallucinated=blue_code,
                blue_ok=(not blue_code) and no_blue, words=words)


def main():
    # Phase 0: tokens/char ratio
    probe = "Unique probe %s. " % uuid.uuid4().hex + FOX * 4000
    msg, think, t, wall = ask(probe, 1)
    ratio = (t.get("prompt_n") or 0) / len(probe)
    print(f"phase0: {len(probe):,} chars -> {t.get('prompt_n')} tok  ratio={ratio:.4f} tok/char", flush=True)

    # Phase 1: speed points (unique nonce, question appended)
    for target in (60_000, 120_000):
        nonce = "Unique long-context speed probe %s. " % uuid.uuid4().hex
        chars = int(target / ratio)
        reps = max(1, (chars - len(nonce)) // len(FOX))
        text = nonce + FOX * reps
        msg, think, t, wall = ask(text + "\n\nWrite a short paragraph about space.", 256)
        line(f"speed {target//1000}K", t, wall, f"| think+content {len(think)+len(msg)} ch")

    # Phase 2: retrieval quality at ~120K
    nonce = "Unique long-context quality probe %s. " % uuid.uuid4().hex
    chars = int(120_000 / ratio)
    reps = max(1, (chars - len(nonce)) // len(FOX))
    body_reps = reps
    positions = [int(body_reps * f) for f in (0.1, 0.5, 0.9)]
    parts, cursor = [], 0
    for (name, code), pos in zip(CODES, positions):
        parts.append(FOX * (pos - cursor))
        parts.append(f" A note in the margin says: the secret code for the {name} door is {code}. ")
        cursor = pos
    parts.append(FOX * (body_reps - cursor))
    text = nonce + "".join(parts) + "\n\n" + QUESTION
    msg, think, t, wall = ask(text, 1024)
    line("quality ~120K", t, wall)
    v = grade(msg)
    print("verdict:", json.dumps(v, ensure_ascii=False), flush=True)
    print("answer:", (msg or think)[:1200].replace("\n", " | "), flush=True)
    out = {"model": MODEL, "prompt_n": t.get("prompt_n"), "timings": t,
           "verdict": v, "content": msg, "thinking_head": think[:500]}
    json.dump(out, open("/mnt/lm/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs/long-context-results/nc-120k-quality.json", "w"),
              indent=2, ensure_ascii=False)
    print("written long-context-results/nc-120k-quality.json", flush=True)


if __name__ == "__main__":
    main()
