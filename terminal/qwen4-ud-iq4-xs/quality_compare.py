#!/usr/bin/env python3
"""Quality comparison across model builds: 6 greedy tasks with automatic grading.

Tasks:3 code (unit-tested),1 SQL (executed against sqlite),1 exact-answer math,
1 JSON schedule (constraint-checked). Every task is graded deterministically.

Usage: quality_compare.py --model <id> [--out results.json] [--max-new 3072]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import requests

WORK = "/home/zzc/projs/Niko1221/Strata/terminal/qwen4-ud-iq4-xs"
URL = "http://127.0.0.1:8080/v1/chat/completions"

# ---------------------------------------------------------------- graders

def extract_code(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1)
    for marker in ("class ", "def "):
        i = text.find(marker)
        if i >= 0:
            return text[i:]
    return None


def run_python(code, test_src, timeout=15):
    """Exec model code + tests in a subprocess; returns (ok, detail)."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + test_src + "\n")
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout)
        out = (p.stdout + p.stderr).strip()
        ok = p.returncode == 0 and "ALL_TESTS_PASS" in out
        return ok, out[-600:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        os.unlink(path)


TEST_LRU = """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10, "get existing"
c.put(3, 30)                      # evicts key2 (LRU:1 was just used)
assert c.get(2) == -1, "evicted key returns -1"
assert c.get(3) == 30, "new key present"
c.put(1, 11)                      # update existing: no eviction, recency refresh
assert c.get(3) == 30, "update must not evict"
assert c.get(1) == 11, "updated value"
assert c.get(9) == -1, "missing key returns -1"
print("ALL_TESTS_PASS")
"""

TEST_MINWINDOW = """
assert min_window_substring("ADOBECODEBANC", "ABC") == "BANC", "classic case"
assert min_window_substring("a", "a") == "a", "single char"
assert min_window_substring("a", "aa") == "", "t longer than s"
assert min_window_substring("ab", "b") == "b", "tail window"
assert min_window_substring("aaflslflsldkalskaaa", "aaa") == "aaa", "trailing run"
assert min_window_substring("xyz", "abc") == "", "no window"
print("ALL_TESTS_PASS")
"""

TEST_MINSTACK = """
s = MinStack()
s.push(5); s.push(3); s.push(7)
assert s.get_min() == 3, "min after pushes"
s.pop()
assert s.get_min() == 3, "min after popping larger"
assert s.top() == 3, "top"
s.pop()
assert s.get_min() == 5, "min when back to one"
s.push(2); s.push(2)
assert s.get_min() == 2, "min with duplicate"
s.pop()
assert s.get_min() == 2, "min stays with duplicate remaining"
print("ALL_TESTS_PASS")
"""

SQL_SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount INTEGER, placed_at TEXT);
INSERT INTO customers VALUES (1,'Alice','NY'),(2,'Bob','SF'),(3,'Carol','NY'),(4,'Dave','Austin');
INSERT INTO orders VALUES
 (1,1,100,'2026-01-05'),(2,1,50,'2026-02-10'),(3,1,25,'2026-03-15'),
 (4,2,80,'2026-01-20'),(5,2,70,'2026-02-25'),
 (6,3,120,'2026-03-02'),(7,3,30,'2026-03-28');
"""

SQL_EXPECT = {
    # Q1: customers with >=2 orders: name, total DESC, ties by name ASC
    1: [("Alice", 175), ("Bob", 150), ("Carol", 150)],
    # Q2: customers with no orders
    2: [("Dave",)],
    # Q3: revenue per city INCLUDING zero cities, DESC
    3: [("NY", 325), ("SF", 150), ("Austin", 0)],
}


def run_sql(query):
    import sqlite3
    con = sqlite3.connect(":memory:")
    con.executescript(SQL_SCHEMA)
    try:
        cur = con.execute(query)
        rows = [tuple(r) for r in cur.fetchall()]
        return rows
    except Exception as e:                       # noqa: BLE001
        return ("ERROR", str(e))
    finally:
        con.close()


def extract_sql(text, n):
    blocks = re.findall(r"```(?:sql)?\s*\n(.*?)```", text, re.S | re.I)
    if len(blocks) >= n:
        return blocks[n - 1]
    if len(blocks) == 1:                          # all queries in one block: split on ";"
        stmts = [s.strip() for s in blocks[0].split(";") if s.strip()]
        stmts = [s for s in stmts if not s.lstrip().upper().startswith("--")]
        if len(stmts) >= n:
            return stmts[n - 1]
    m = re.split(rf"(?:^|\n)\s*(?:{n}[.)]|Q{n}[.:])", text)
    if len(m) > 1:
        seg = m[1]
        seg = re.split(r"\n\s*(?:\d[.)]|Q\d)", seg)[0]
        return seg
    return blocks[0] if blocks else None


# ---------------------------------------------------------------- tasks

def grade_sql(t):
    details, ok = [], True
    for i in (1, 2, 3):
        rows = run_sql(extract_sql(t, i) or "")
        err = isinstance(rows, tuple) and rows and rows[0] == "ERROR"
        good = (not err) and rows == SQL_EXPECT[i]
        ok = ok and good
        details.append(f"Q{i}={'ok' if good else repr(rows)}")
    return ok, " ".join(details)


def grade_math(t):
    m = re.search(r"ANSWER:\s*(-?\d+)", t)
    if m is None:
        return False, "no ANSWER line"
    val = int(m.group(1))
    return val == 401, f"got {val}, want 401"


def grade_schedule(t):
    m = re.search(r"```json\s*\n(.*?)```", t, re.S | re.I)
    if not m:
        return False, "no json block"
    try:
        o = json.loads(m.group(1)).get("order")
    except Exception as e:                        # noqa: BLE001
        return False, f"json error: {e}"
    checks = [
        isinstance(o, list) and sorted(o) == list("ABCDE"),
        isinstance(o, list) and o and o[0] == "C",
        isinstance(o, list) and "A" in o and o.index("A") + 1 < len(o) and o[o.index("A") + 1] == "B",
        isinstance(o, list) and "D" in o and "B" in o and o.index("D") > o.index("B"),
        isinstance(o, list) and "E" in o and "A" in o and o.index("E") > o.index("A"),
    ]
    return all(checks), f"order={o} checks={checks}"


TASKS = [
    dict(
        name="code_lru",
        prompt=(
            "Write a Python class LRUCache with:\n"
            "- __init__(self, capacity: int)\n"
            "- get(self, key) -> value, or -1 if absent; a get refreshes the key's recency\n"
            "- put(self, key, value): inserts or updates; if capacity is exceeded, the "
            "least-recently-used key (excluding the one just written/updated) is evicted\n"
            "Use only the Python standard library. Put the class in one ```python code block."
        ),
        grade=lambda t: run_python(extract_code(t) or "", TEST_LRU),
    ),
    dict(
        name="code_minwindow",
        prompt=(
            "Write a function min_window_substring(s: str, t: str) -> str returning the "
            "shortest substring of s containing every character of t (with multiplicity), "
            "or \"\" if none exists. O(len(s)+len(t)) time. Handle duplicates and the case "
            "where t is longer than s. Put it in one ```python code block."
        ),
        grade=lambda t: run_python(extract_code(t) or "", TEST_MINWINDOW),
    ),
    dict(
        name="code_minstack",
        prompt=(
            "Write a class MinStack supporting push(val), pop(), top() and get_min(), all "
            "in O(1) average time, including when duplicate minimum values are pushed. "
            "pop/top on an empty stack should raise IndexError. "
            "Put the class in one ```python code block."
        ),
        grade=lambda t: run_python(extract_code(t) or "", TEST_MINSTACK),
    ),
    dict(
        name="sql_queries",
        prompt=(
            "Database tables:\n" + SQL_SCHEMA + "\n"
            "Write THREE SQL queries. Put each in its own ```sql code block, in order:\n"
            "Q1: customers with at least 2 orders: their name and total order amount; "
            "order by total DESC, then name ASC.\n"
            "Q2: customers who placed no orders: their name only (use a LEFT JOIN / NOT EXISTS, "
            "not a subquery on orders alone if you can avoid it).\n"
            "Q3: total revenue per city, INCLUDING cities with zero revenue; "
            "order by revenue DESC, city ASC. Columns: city, revenue.\n"
            "Answer with the three code blocks only, no explanation needed."
        ),
        grade=grade_sql,
    ),
    dict(
        name="math_exact",
        prompt=(
            "How many integers between 1 and 1000 inclusive are divisible by 3 or by 5 "
            "but NOT divisible by 15?\n"
            "End your answer with a line of the exact form: ANSWER: <integer>"
        ),
        grade=grade_math,
    ),
    dict(
        name="schedule_json",
        prompt=(
            "Five meetings A(60min), B(45min), C(30min), D(75min), E(20min) go in one room, "
            "one after another starting09:00. Constraints:\n"
            "1. C is first.\n"
            "2. A is immediately before B (consecutive, A then B).\n"
            "3. D starts after B ends.\n"
            "4. E starts after A starts.\n"
            "Reply with ONLY a JSON object in a ```json code block: "
            "{\"order\": [five uppercase letters]} satisfying every constraint."
        ),
        grade=grade_schedule,
    ),
]


# ---------------------------------------------------------------- runner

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("BENCH_MODEL", "qwen4-35b-a3b-ud-iq4_xs"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-new", type=int, default=3072)
    a = ap.parse_args()
    key = open(f"{WORK}/run/api-key.txt", encoding="utf-8").read().strip()
    results = []
    passed = 0
    for task in TASKS:
        msg, t, wall = ask(a.model, task["prompt"], a.max_new, key)
        try:
            ok, detail = task["grade"](msg)
        except Exception as e:                    # noqa: BLE001
            ok, detail = False, f"grader error: {e}"
        passed += bool(ok)
        row = dict(task=task["name"], ok=bool(ok), wall_s=round(wall, 1),
                   decode_n=t.get("predicted_n"), decode_tps=t.get("predicted_per_second"),
                   drafts=f"{t.get('draft_n')}/{t.get('draft_n_accepted')}",
                   detail=detail[:400], answer_head=msg[:160].replace("\n", " "))
        results.append(row)
        print(f"{'PASS' if ok else 'FAIL'} {task['name']:15s} {wall:5.1f}s  decode {t.get('predicted_n')} "
              f"@ {t.get('predicted_per_second')}  drafts {t.get('draft_n')}/{t.get('draft_n_accepted')}", flush=True)
        if not ok:
            print(f"     detail: {detail[:300]}", flush=True)
    print(f"== {a.model}: {passed}/{len(TASKS)} passed ==", flush=True)
    out = a.out or f"{WORK}/quality-results/{a.model}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"model": a.model, "passed": passed, "total": len(TASKS), "rows": results},
              open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("written", out, flush=True)


if __name__ == "__main__":
    main()
