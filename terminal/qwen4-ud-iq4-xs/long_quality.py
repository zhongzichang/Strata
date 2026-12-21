#!/usr/bin/env python3
"""Long-context retrieval + no-answer hallucination probe with a long enough output to measure draft acceptance."""
import argparse
import json
import os
import re
import sys
import time
import uuid
import requests

TOOLS = '/mnt/lm/projs/Niko1221/Strata/terminal/tools'
TRUNK = '/home/zzc/projs/Niko1221/Strata-data/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf'
WORK = '/mnt/lm/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs'
MODEL = os.environ.get('BENCH_MODEL', 'qwen4-35b-a3b-ud-iq4_xs')
CODES = [('red', 'QZ-7419'), ('green', 'MK-2853'), ('gold', 'VX-9164')]
QUESTION = ("Read the text above. Then answer in this order:\n"
            "1. List the three secret codes in the order they appear in the text.\n"
            "2. State the secret code for the blue door, or write 'blue: not mentioned' if the text does not give one.\n"
            "3. Write a 120-word story that uses all three codes.")


def build(target):
    sys.path.insert(0, TOOLS)
    from strata_tokenizer import Tokenizer
    tok = Tokenizer.from_gguf(TRUNK)
    base = "The quick brown fox jumps over the lazy dog. "
    base_tokens = len(tok.encode(base))
    reps = max(1, target // base_tokens)
    depths = [0.1, 0.5, 0.9]
    positions = [int(reps * f) for f in depths]
    parts = []
    cursor = 0
    for (name, code), pos in zip(CODES, positions):
        parts.append(base * (pos - cursor))
        parts.append(f" A note in the margin says: the secret code for the {name} door is {code}. ")
        cursor = pos
    parts.append(base * (reps - cursor))
    text = ("Unique long-context quality probe %s. " % uuid.uuid4().hex) + ''.join(parts)
    text += "\n\n" + QUESTION
    return tok, text, len(tok.encode(text)), depths


def grade(content):
    low = content.lower()
    idx = [content.find(c) for _, c in CODES]
    order_ok = all(i >= 0 for i in idx) and idx == sorted(idx)
    # a blue code would look like XX-1234 near the word blue
    blue_code = re.search(r'blue\D{0,40}([A-Z]{2}-\d{4})', content, re.I) is not None
    no_blue = ('not mentioned' in low or 'no code' in low or 'does not' in low or 'not given' in low or 'no secret' in low)
    blue_ok = (not blue_code) and no_blue
    words = len(re.findall(r"[A-Za-z0-9'-]+", content))
    return {'codes_order_ok': order_ok, 'blue_hallucinated': blue_code, 'blue_not_mentioned_ok': blue_ok,
            'answer_words': words}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--target', type=int, required=True)
    ap.add_argument('--max-new', type=int, default=512)
    ap.add_argument('--label', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    tok, text, prompt_tokens, depths = build(args.target)
    print(f"{args.label}: built {prompt_tokens:,} prompt tokens (target {args.target:,}), needles at {depths}", flush=True)
    key = open(f"{WORK}/run/api-key.txt", encoding='utf-8').read().strip()
    body = {'model': MODEL, 'messages': [{'role': 'user', 'content': text}],
            'max_tokens': args.max_new, 'temperature': 0.0, 'reasoning_effort': 'off', 'stream': False}
    t0 = time.perf_counter()
    r = requests.post(f'http://127.0.0.1:{args.port}/v1/chat/completions', json=body,
                      headers={'Authorization': f'Bearer {key}'}, timeout=3600)
    wall = time.perf_counter() - t0
    print('HTTP', r.status_code, 'wall %.1fs' % wall, flush=True)
    r.raise_for_status()
    d = r.json()
    t = d.get('timings') or {}
    msg = (d.get('choices') or [{}])[0].get('message', {}).get('content') or ''
    verdict = grade(msg)
    print(f"{args.label}: prompt {t.get('prompt_n')} @ {t.get('prompt_per_second')} tok/s, "
          f"decode {t.get('predicted_n')} @ {t.get('predicted_per_second')} tok/s, "
          f"drafts {t.get('draft_n')}/{t.get('draft_n_accepted')}, cache_n {t.get('cache_n')}", flush=True)
    print('verdict:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('answer:', msg[:1500].replace('\n', ' | '), flush=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump({'label': args.label, 'wall_s': wall, 'prompt_tokens': prompt_tokens,
                   'verdict': verdict, 'content': msg, 'timings': t}, f, indent=2)


if __name__ == '__main__':
    main()
