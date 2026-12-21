#!/usr/bin/env python3
"""Harder quality suites: HumanEval 0-39 (official tests executed) + GSM8K reasoning (exact answers).

Modes:
  --validate              grade canonical solutions / gold answers (no model) — harness self-test
  --suite humaneval|gsm8k --model <id> [--out F] [--limit N]   run one suite against a live server
  --run-all               orchestrate: switch 8080 through ud -> iq3s -> iq3xxs, run both suites each

Greedy throughout. Data: quality-results/data/{HumanEval.jsonl.gz,gsm8k_test.jsonl}.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import requests

WORK = "/home/zzc/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs"
REPO = "/mnt/lm/projs/Niko1221/Strata"
URL = "http://127.0.0.1:8080/v1/chat/completions"
DATA = f"{WORK}/quality-results/data"
STOPS = ["\nclass", "\ndef", "\nprint", "\n#"]          # official HumanEval stop sequences

sys.path.insert(0, WORK)
from quality_compare import extract_code                  # noqa: E402


def load_humaneval(limit=40):
    with gzip.open(f"{DATA}/HumanEval.jsonl.gz", "rt") as f:
        return [json.loads(l) for l in f][:limit]


def load_gsm8k(limit=60):
    out = []
    for line in open(f"{DATA}/gsm8k_test.jsonl", encoding="utf-8"):
        g = json.loads(line)
        gold = g["answer"].split("####")[-1].strip().replace(",", "")
        if re.fullmatch(r"-?\d+", gold):
            out.append(dict(q=g["question"], gold=int(gold)))
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------- graders

def humaneval_run(prompt, completion, test_src, entry, timeout=20):
    """Official-style check: exec(prompt+stopped completion + test + check(entry))."""
    for s in STOPS:
        i = completion.find(s)
        if i >= 0:
            completion = completion[:i]
    program = prompt + completion + "\n" + test_src + f"\ncheck({entry})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout)
        ok = p.returncode == 0
        return ok, ("" if ok else (p.stdout + p.stderr)[-400:])
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        os.unlink(path)


def grade_gsm(text, gold):
    ms = re.findall(r"ANSWER:\s*(-?[\d,]+(?:\.\d+)?)", text)
    if ms:
        val = float(ms[-1].replace(",", ""))
    else:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        if not nums:
            return False, "no number in answer"
        val = float(nums[-1].replace(",", ""))
    return val == gold, f"got {val:g}, want {gold}"


# ---------------------------------------------------------------- model calls

def ask(model, prompt, max_new, key):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new, "temperature": 0.0, "reasoning_effort": "off", "stream": False}
    t0 = time.time()
    r = requests.post(URL, json=body, headers={"Authorization": f"Bearer {key}"}, timeout=1800)
    r.raise_for_status()
    d = r.json()
    t = d.get("timings") or {}
    msg = (d.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    return msg, t, time.time() - t0


def run_humaneval(model, key, limit, out):
    rows, passed = [], 0
    for i, task in enumerate(load_humaneval(limit)):
        prompt = ("Write the COMPLETE Python function below (its signature, docstring and body, "
                  "self-contained and correctly indented) in one ```python code block, "
                  "no explanation.\n\n" + task["prompt"])
        msg, t, wall = ask(model, prompt, 1024, key)
        code = extract_code(msg)
        if code is None:
            code = msg
        ok, detail = humaneval_run(task["prompt"], code, task["test"], task["entry_point"])
        passed += ok
        rows.append(dict(task=task["task_id"], ok=ok, wall_s=round(wall, 1),
                         decode_n=t.get("predicted_n"), drafts=f"{t.get('draft_n')}/{t.get('draft_n_accepted')}",
                         sha=hashlib.sha256(msg.encode()).hexdigest()[:16],
                         detail=detail[:300]))
        print(f"  {'PASS' if ok else 'FAIL'} {task['task_id']:16s} {wall:5.1f}s "
              f"decode {t.get('predicted_n')} drafts {t.get('draft_n')}/{t.get('draft_n_accepted')}"
              + ("" if ok else f"  {detail[:120]}"), flush=True)
    print(f"== humaneval: {passed}/{limit} ==", flush=True)
    save(out, "humaneval", model, passed, limit, rows)
    return passed


def run_gsm8k(model, key, limit, out):
    rows, passed = [], 0
    for i, item in enumerate(load_gsm8k(limit)):
        prompt = (item["q"] + "\n\nThink step by step. End your reply with a line of the "
                  "exact form: ANSWER: <integer>")
        msg, t, wall = ask(model, prompt, 1024, key)
        ok, detail = grade_gsm(msg, item["gold"])
        passed += ok
        rows.append(dict(i=i, ok=ok, wall_s=round(wall, 1), gold=item["gold"],
                         decode_n=t.get("predicted_n"), drafts=f"{t.get('draft_n')}/{t.get('draft_n_accepted')}",
                         sha=hashlib.sha256(msg.encode()).hexdigest()[:16],
                         detail=detail[:200]))
        print(f"  {'PASS' if ok else 'FAIL'} gsm/{i:<3d} {wall:5.1f}s gold={item['gold']} {detail}"
              + ("" if ok else f" | {msg[-120:].replace(chr(10),' ')}"), flush=True)
    print(f"== gsm8k: {passed}/{limit} ==", flush=True)
    save(out, "gsm8k", model, passed, limit, rows)
    return passed


def save(out, suite, model, passed, total, rows):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(suite=suite, model=model, passed=passed, total=total, rows=rows),
              open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("written", out, flush=True)


# ---------------------------------------------------------------- validate / orchestrate

def validate():
    he = load_humaneval(40)
    ok = sum(humaneval_run(t["prompt"], t["canonical_solution"], t["test"], t["entry_point"])[0] for t in he)
    print(f"HumanEval canonical solutions: {ok}/40 (must be 40)")
    bad = sum(humaneval_run(t["prompt"], "    pass\n", t["test"], t["entry_point"])[0] for t in he)
    print(f"HumanEval 'pass' stub: {bad}/40 pass (must be ~0)")
    gs = load_gsm8k(60)
    ok = sum(grade_gsm(f"ANSWER: {g['gold']}", g["gold"])[0] for g in gs)
    print(f"GSM8K gold answers: {ok}/60 (must be 60)")
    bad = sum(grade_gsm("ANSWER: 999999", g["gold"])[0] for g in gs)
    print(f"GSM8K wrong answer: {bad}/60 pass (must be 0)")


MODELS = [
    ("ud", "", "qwen4-35b-a3b-ud-iq4_xs"),
    ("iq3s", "terminal/strata-gsq-rco-iq3s.json", "qwen4-35b-a3b-gsq-rco-iq3_s"),
    ("iq3xxs", "terminal/strata-gsq-rco-iq3xxs.json", "qwen4-35b-a3b-gsq-rco-iq3_xxs"),
]


def switch(config):
    subprocess.run([f"{REPO}/terminal/qwen4-ud-iq4-xs/stop-qwen4.sh"], cwd=REPO, check=False,
                   capture_output=True, text=True)
    cmd = [f"{REPO}/terminal/qwen4-ud-iq4-xs/start-qwen4.sh"]
    if config:
        cmd.append(f"{REPO}/{config}")
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=360)
    if "READY" not in p.stdout:
        raise SystemExit(f"start failed: {p.stdout[-500:]} {p.stderr[-500:]}")


def run_all(limit_he, limit_gsm):
    key = open(f"{WORK}/run/api-key.txt", encoding="utf-8").read().strip()
    summary = []
    for label, config, model in MODELS:
        print(f"\n########## {label} ({model}) ##########", flush=True)
        switch(config)
        h = run_humaneval(model, key, limit_he, f"{WORK}/quality-results/hard-humaneval-{label}.json")
        g = run_gsm8k(model, key, limit_gsm, f"{WORK}/quality-results/hard-gsm8k-{label}.json")
        summary.append(dict(label=label, humaneval=f"{h}/{limit_he}", gsm8k=f"{g}/{limit_gsm}"))
    print("\n==== SUMMARY ====", flush=True)
    for s in summary:
        print(f"  {s['label']:8s} HumanEval {s['humaneval']:9s} GSM8K {s['gsm8k']}", flush=True)
    json.dump(summary, open(f"{WORK}/quality-results/hard-summary.json", "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--suite", choices=["humaneval", "gsm8k"])
    ap.add_argument("--model", default=os.environ.get("BENCH_MODEL", "qwen4-35b-a3b-ud-iq4_xs"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--limit-he", type=int, default=40)
    ap.add_argument("--limit-gsm", type=int, default=60)
    a = ap.parse_args()
    if a.validate:
        return validate()
    key = open(f"{WORK}/run/api-key.txt", encoding="utf-8").read().strip()
    if a.run_all:
        return run_all(a.limit_he, a.limit_gsm)
    if a.suite == "humaneval":
        run_humaneval(a.model, key, a.limit or 40,
                      a.out or f"{WORK}/quality-results/hard-humaneval-live.json")
    elif a.suite == "gsm8k":
        run_gsm8k(a.model, key, a.limit or 60,
                  a.out or f"{WORK}/quality-results/hard-gsm8k-live.json")
    else:
        ap.error("choose --validate, --suite or --run-all")


if __name__ == "__main__":
    main()
