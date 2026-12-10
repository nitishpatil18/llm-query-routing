import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

import httpx
from dotenv import load_dotenv

load_dotenv(".env")
KEY = os.environ["GEMINI_API_KEY"]
MODEL = "gemini-3.1-flash-lite"
URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
OUT = "results/run_samples_gemini.jsonl"
BASE = "results/run_results_gemini.jsonl"
SCOPE = ("mmlu", "mmlupro")
PRIORITY = ["mmlupro", "mmlu"]  # same order as the large-model run
MAX_TOKENS = 4096
SLEEP = 4.5  # stays under 15 requests per minute
LETTERS = "ABCDEFGHIJ"

K = 4
LIMIT = None
for a in sys.argv[1:]:
    if a.startswith("--k="):
        K = int(a.split("=")[1])
    elif a.startswith("--limit="):
        LIMIT = int(a.split("=")[1])
    else:
        sys.exit(f"unknown argument {a}")

with open("data/benchmark_v2.json") as f:
    rows = json.load(f)
random.Random(7).shuffle(rows)
rows = [r for r in rows if r["source"] in SCOPE]
rows.sort(key=lambda r: PRIORITY.index(r["source"]))
if LIMIT:
    rows = rows[:LIMIT]


class DailyQuota(Exception):
    pass


def build_prompt(row):
    c = row["choices"]
    opts = "\n".join(f"{LETTERS[i]}. {c[i]}" for i in range(len(c)))
    ls = list(LETTERS[:len(c)])
    listing = ", ".join(ls[:-1]) + ", or " + ls[-1]
    return f"Question: {row['question']}\n{opts}\n\nAnswer with just the letter ({listing})."


def parse_letter(text, n):
    valid = LETTERS[:n]
    t = text.strip().upper()
    if t and t[0] in valid and (len(t) == 1 or not t[1].isalnum()):
        return t[0]
    m = re.search(r"ANSWER\s*(?:IS|:)?\s*\(?([" + valid + r"])\b", t)
    if m:
        return m.group(1)
    found = re.findall(r"\b([" + valid + r"])\b", t)
    return found[-1] if found else None


def retry_delay(j, text):
    for d in (j.get("error", {}).get("details") or []):
        v = d.get("retryDelay")
        if v:
            m = re.match(r"([\d.]+)s", v)
            if m:
                return float(m.group(1))
    m = re.search(r"retry in ([\d.]+)s", text)
    return float(m.group(1)) if m else 60.0


def call(prompt):
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"maxOutputTokens": MAX_TOKENS}}
    errors = 0
    waits = 0
    while True:
        try:
            r = httpx.post(URL.format(MODEL), headers={"x-goog-api-key": KEY}, json=body, timeout=180)
        except httpx.HTTPError:
            errors += 1
            if errors >= 3:
                raise
            time.sleep(5 * errors)
            continue
        try:
            j = r.json()
        except Exception:
            j = {}
        if r.status_code == 200:
            return j
        full = str(j.get("error", {}).get("message"))
        if r.status_code == 429:
            qids = []
            for det in (j.get("error", {}).get("details") or []):
                for v in det.get("violations", []) or []:
                    qids.append(f"{v.get('quotaId') or v.get('quotaMetric')}={v.get('quotaValue')}")
            if any("PerDay" in q for q in qids) or (not qids and "PerDay" in r.text):
                raise DailyQuota(str(sorted(set(qids))))
            waits += 1
            if waits > 50:
                raise RuntimeError("HTTP 429 too many waits")
            wait = retry_delay(j, full)
            print(f"  429 {sorted(set(qids))} waiting {wait:.0f}s", flush=True)
            time.sleep(wait + 5)
            continue
        if r.status_code in (500, 502, 503, 504):
            errors += 1
            if errors >= 2:
                raise RuntimeError(f"HTTP {r.status_code} {full[:120]}")
            time.sleep(30)
            continue
        if r.status_code in (400, 401, 403) and "API key" in full:
            sys.exit(f"api key rejected: {full[:120]}")
        raise RuntimeError(f"HTTP {r.status_code} {full[:200]}")


done = set()
if os.path.exists(OUT):
    with open(OUT) as f:
        for line in f:
            r = json.loads(line)
            if "error" not in r:
                done.add((r["id"], r["k"]))

todo = [(row, k) for row in rows for k in range(1, K + 1) if (row["id"], k) not in done]
print(f"{len(todo)} of {len(rows) * K} samples to run (k={K}, {len(rows)} questions)", flush=True)
fails = 0
with open(OUT, "a") as out_f:
    for n, (row, k) in enumerate(todo, 1):
        base = {"id": row["id"], "source": row["source"], "k": k}
        try:
            j = call(build_prompt(row))
            cand = (j.get("candidates") or [{}])[0]
            parts = cand.get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            u = j.get("usageMetadata", {})
            record = dict(base, parsed_answer=parse_letter(text, len(row["choices"])),
                          prompt_tokens=u.get("promptTokenCount", 0),
                          completion_tokens=u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0),
                          finish_reason=cand.get("finishReason", "NO_CANDIDATE"))
            fails = 0
        except DailyQuota as e:
            print(f"daily quota hit: {e}. rerun after the reset, it resumes where it stopped.", flush=True)
            break
        except Exception as e:
            record = dict(base, error=f"{type(e).__name__}: {str(e)[:200]}")
            fails += 1
        out_f.write(json.dumps(record) + "\n")
        out_f.flush()
        print(f"{n}/{len(todo)}", flush=True)
        if fails >= 2:
            print("2 failures in a row, stopping. rerun later.", flush=True)
            break
        time.sleep(SLEEP)

# calibration check: does agreement among the K+1 small answers predict the original answer's correctness?
orig = {}
with open(BASE) as f:
    for line in f:
        r = json.loads(line)
        if r["tier"] == "small" and "error" not in r:
            orig[r["id"]] = r
by_id = defaultdict(dict)
with open(OUT) as f:
    for line in f:
        r = json.loads(line)
        if "error" not in r:
            by_id[r["id"]][r["k"]] = r["parsed_answer"]
stats = defaultdict(lambda: [0, 0])
for rid, ks in by_id.items():
    if len(ks) < K or rid not in orig:
        continue
    answers = [orig[rid]["parsed_answer"]] + [ks[k] for k in range(1, K + 1)]
    share = Counter(map(str, answers)).most_common(1)[0][1] / (K + 1)
    stats[share][0] += 1
    stats[share][1] += int(orig[rid]["correct"])
print(f"\nquestions with all {K} samples: {sum(v[0] for v in stats.values())}")
print("agreement among the small model's answers vs accuracy of its original answer:")
for share in sorted(stats, reverse=True):
    n_, c_ = stats[share]
    print(f"  majority share={share:.1f} n={n_:3d} acc={c_ / n_:.3f}")
