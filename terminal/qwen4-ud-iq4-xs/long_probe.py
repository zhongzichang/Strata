#!/usr/bin/env python3
"""Long-context probe: build ~target tokens with the model tokenizer and send one request."""
import argparse
import json
import os
import sys
import time
import uuid
import requests

TOOLS = '/mnt/lm/projs/Niko1221/Strata/terminal/tools'
TRUNK = '/home/zzc/projs/Niko1221/Strata-data/models/qwen4-35b-a3b/trunk40-UD-IQ4_XS.gguf'
WORK = '/mnt/lm/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs'
MODEL = os.environ.get('BENCH_MODEL', 'qwen4-35b-a3b-ud-iq4_xs')

sys.path.insert(0, TOOLS)
from strata_tokenizer import Tokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--target', type=int, required=True)
    ap.add_argument('--max-new', type=int, default=64)
    ap.add_argument('--label', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    tok = Tokenizer.from_gguf(TRUNK)
    base = "The quick brown fox jumps over the lazy dog. "
    base_tokens = len(tok.encode(base))
    reps = max(1, args.target // base_tokens)
    text = "Unique long-context probe %s. " % uuid.uuid4().hex + base * reps
    prompt_tokens = len(tok.encode(text))
    print(f"{args.label}: built {prompt_tokens:,} prompt tokens (target {args.target:,})", flush=True)
    key = open(f"{WORK}/run/api-key.txt", encoding='utf-8').read().strip()
    body = {'model': MODEL,
            'messages': [{'role': 'user', 'content': text + "\n\nReply with the single word OK."}],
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
    print(f"{args.label}: prompt {t.get('prompt_n')} @ {t.get('prompt_per_second')} tok/s, "
          f"decode {t.get('predicted_n')} @ {t.get('predicted_per_second')} tok/s, "
          f"drafts {t.get('draft_n')}/{t.get('draft_n_accepted')}, cache_n {t.get('cache_n')}", flush=True)
    print('answer:', msg[:120].replace('\n', ' '), flush=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump({'label': args.label, 'wall_s': wall, 'prompt_tokens': prompt_tokens,
                   'content': msg, 'timings': t}, f, indent=2)


if __name__ == '__main__':
    main()
