#!/usr/bin/env python3
"""PLE table comparison on GSQ-RCO IQ3_XXS: IQ4_NL (current) vs Q8_0 vs BF16.

Per variant: switch config -> speed probe (4 fixed prompts: tok/s, acceptance, answer sha)
-> HumanEval0-39 + GSM8K60 (pass rate + answer sha) -> one unique-nonce 254K decode point.
Answer shas across variants show whether the PLE table touches the final output at all
(if PLE only feeds verified drafts, every sha must match and only speed moves).

Usage: ple_compare.py            (run all three variants, end back on the baseline config)
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import requests

WORK = "/home/zzc/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs"
REPO = "/mnt/lm/projs/Niko1221/Strata"
URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "qwen4-35b-a3b-gsq-rco-iq3_xxs"

sys.path.insert(0, WORK)
from quality_hard import ask, run_humaneval, run_gsm8k            # noqa: E402

VARIANTS = [
    ("iq4nl", "terminal/strata-gsq-rco-iq3xxs.json"),
    ("q8", "terminal/strata-gsq-rco-iq3xxs-pleq8.json"),
    ("bf16", "terminal/strata-gsq-rco-iq3xxs-plebf16.json"),
]

SPEED_TASKS = [
    ("chat", "Explain what a mixture-of-experts model is, briefly.", 128),
    ("code", "Write a Python function that merges two sorted lists without using sorted(), "
             "with a docstring and type hints.", 192),
    ("sql", "Write a SQLite schema for a library: books, authors, loans. Include primary and "
            "foreign keys and two useful indexes. Then give the query for the books currently "
            "on loan.", 192),
    ("agent", "You are a coding assistant. A user reports that the Windows app cannot attach "
              ".mq4 files. List your investigation steps and the files you would inspect.", 192),
]


def switch(config):
    subprocess.run([f"{WORK}/stop-qwen4.sh"], cwd=REPO, check=False, capture_output=True, text=True)
    cmd = [f"{WORK}/start-qwen4.sh", f"{REPO}/{config}"]
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=420)
    if "READY" not in p.stdout:
        raise SystemExit(f"start failed for {config}: {p.stdout[-400:]} {p.stderr[-400:]}")
    log = json.load(open(f"{REPO}/{config}", encoding="utf-8"))["log"]
    ple_lines = []
    try:
        for line in open(log, encoding="utf-8", errors="replace"):
            if re.search(r"ple|ngram", line, re.I):
                ple_lines.append(line.strip()[:180])
    except OSError:
        pass
    return ple_lines[-3:]


def speed_probe(key, key_name):
    rows = []
    for name, prompt, n in SPEED_TASKS:
        msg, t, wall = ask(MODEL, prompt, n, key)
        dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
        row = dict(task=name, decode_tps=t.get("predicted_per_second"), decode_n=t.get("predicted_n"),
                   drafts=f"{dn}/{da}", acc=round(100 * da / dn, 1) if dn else None,
                   sha=hashlib.sha256(msg.encode()).hexdigest()[:16], wall_s=round(wall, 2))
        rows.append(row)
        print(f"  speed {name:6s} {row['decode_tps']:>7} tok/s  drafts {dn}/{da} "
              f"({row['acc']}%)  sha {row['sha']}", flush=True)
    out = f"{WORK}/quality-results/ple-speed-{key_name}.json"
    json.dump(rows, open(out, "w"), indent=2)
    return rows


def long_point(key_name):
    env = dict(os.environ, BENCH_MODEL=MODEL)
    p = subprocess.run([sys.executable, f"{WORK}/bench-long.py", "280000", "256"],
                       cwd=WORK, env=env, capture_output=True, text=True, timeout=600)
    text = p.stdout
    open(f"{WORK}/logs/ple-long-{key_name}.log", "w").write(text + p.stderr)
    m_prompt = re.search(r"prompt: ([\d,]+) tok @ ([\d.]+) tok/s", text)
    m_decode = re.search(r"decode: (\d+) tok @ ([\d.]+) tok/s", text)
    m_drafts = re.search(r"drafts: (\d+) accepted: (\d+)", text)
    row = dict(prompt_n=m_prompt.group(1) if m_prompt else None,
               prompt_tps=float(m_prompt.group(2)) if m_prompt else None,
               decode_n=int(m_decode.group(1)) if m_decode else None,
               decode_tps=float(m_decode.group(2)) if m_decode else None,
               drafts=f"{m_drafts.group(1)}/{m_drafts.group(2)}" if m_drafts else None)
    print(f"  long 254K: prefill {row['prompt_tps']} tok/s, decode {row['decode_tps']} "
          f"({row['decode_n']} tok), drafts {row['drafts']}", flush=True)
    return row


def sha_sets(path):
    d = json.load(open(path, encoding="utf-8"))
    key = "task" if "task" in d["rows"][0] else "i"
    return {r[key]: r.get("sha") for r in d["rows"]}


def identity_report():
    print("\n==== answer identity across PLE variants (same prompt, greedy) ====", flush=True)
    report = {}
    for suite in ("humaneval", "gsm8k", "speed"):
        maps = {}
        for v, _ in VARIANTS:
            if suite == "speed":
                rows = json.load(open(f"{WORK}/quality-results/ple-speed-{v}.json"))
                maps[v] = {r["task"]: r["sha"] for r in rows}
            else:
                maps[v] = sha_sets(f"{WORK}/quality-results/hard-{suite}-ple-{v}.json")
        keys = sorted(set.intersection(*(set(m) for m in maps.values())), key=str)
        same = [k for k in keys if len({maps[v][k] for v, _ in VARIANTS}) == 1]
        diff = [k for k in keys if k not in same]
        report[suite] = dict(total=len(keys), identical=len(same), differing=diff)
        print(f"  {suite:10s} {len(same)}/{len(keys)} identical"
              + (f"  differing: {diff[:12]}" if diff else "  (PLE does not touch output)"), flush=True)
    json.dump(report, open(f"{WORK}/quality-results/ple-identity.json", "w"), indent=2)
    return report


def main():
    key = open(f"{WORK}/run/api-key.txt", encoding="utf-8").read().strip()
    summary = []
    for v, config in VARIANTS:
        print(f"\n########## PLE variant: {v} ##########", flush=True)
        ple_lines = switch(config)
        for line in ple_lines:
            print(f"  log: {line}", flush=True)
        speed = speed_probe(key, v)
        h = run_humaneval(MODEL, key, 40, f"{WORK}/quality-results/hard-humaneval-ple-{v}.json")
        g = run_gsm8k(MODEL, key, 60, f"{WORK}/quality-results/hard-gsm8k-ple-{v}.json")
        lng = long_point(v)
        accs = [r["acc"] for r in speed if r["acc"] is not None]
        summary.append(dict(variant=v, speed_tps=[r["decode_tps"] for r in speed],
                            speed_acc=accs, humaneval=h, gsm8k=g, long=lng, ple_log=ple_lines))
    print("\n==== SUMMARY ====", flush=True)
    for s in summary:
        print(f"  {s['variant']:6s} HE {s['humaneval']}/40  GSM {s['gsm8k']}/60  "
              f"short decode {s['speed_tps']}  short acc {s['speed_acc']}  "
              f"long decode {s['long']['decode_tps']} acc-drafts {s['long']['drafts']}", flush=True)
    identity_report()
    json.dump(summary, open(f"{WORK}/quality-results/ple-summary.json", "w"), indent=2)
    switch(VARIANTS[0][1])                       # end on the baseline config
    print("done; back on baseline (iq4nl) config", flush=True)


if __name__ == "__main__":
    main()
