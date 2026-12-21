#!/usr/bin/env python3
"""Concurrent-request benchmark: N simultaneous chat completions, per-request and aggregate throughput."""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import requests

WORK = '/mnt/lm/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs'
MODEL = 'qwen4-35b-a3b-ud-iq4_xs'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--max-new', type=int, default=128)
    ap.add_argument('--label', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    key = open(f"{WORK}/run/api-key.txt", encoding='utf-8').read().strip()

    def one(i):
        name = f"Keeper{i}"
        body = {'model': MODEL,
                'messages': [{'role': 'user', 'content':
                              f"Write a 120-word story about a lighthouse keeper named {name}."}],
                'max_tokens': args.max_new, 'temperature': 0.0, 'reasoning_effort': 'off', 'stream': False}
        t0 = time.perf_counter()
        r = requests.post(f'http://127.0.0.1:{args.port}/v1/chat/completions', json=body,
                          headers={'Authorization': f'Bearer {key}'}, timeout=1800)
        wall = time.perf_counter() - t0
        r.raise_for_status()
        d = r.json()
        t = d.get('timings') or {}
        return {'i': i, 'wall': wall, 'predicted_n': t.get('predicted_n'),
                'prompt_n': t.get('prompt_n'), 'predicted_per_second': t.get('predicted_per_second'),
                'draft_n': t.get('draft_n'), 'draft_n_accepted': t.get('draft_n_accepted'),
                'content': ((d.get('choices') or [{}])[0].get('message', {}) or {}).get('content', '')[:80]}

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.n) as ex:
        results = list(ex.map(one, range(args.n)))
    batch_wall = time.perf_counter() - t0
    total_pred = sum(r['predicted_n'] or 0 for r in results)
    agg = total_pred / batch_wall if batch_wall else 0
    per = [r['predicted_per_second'] or 0 for r in results]
    print(f"{args.label}: n={args.n} batch_wall {batch_wall:.2f}s total_pred {total_pred} "
          f"aggregate {agg:.1f} tok/s; per-request decode min/med/max "
          f"{min(per):.1f}/{sorted(per)[len(per)//2]:.1f}/{max(per):.1f}", flush=True)
    for r in results:
        print(f"  #{r['i']}: wall {r['wall']:.2f}s prompt {r['prompt_n']} pred {r['predicted_n']} "
              f"@{r['predicted_per_second']} tok/s drafts {r['draft_n']}/{r['draft_n_accepted']}", flush=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump({'label': args.label, 'n': args.n, 'batch_wall': batch_wall, 'total_pred': total_pred,
                   'aggregate': agg, 'results': results}, f, indent=2)


if __name__ == '__main__':
    main()
