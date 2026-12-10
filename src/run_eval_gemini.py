import json
import os
import random
import re
import sys
import time
from collections import defaultdict

import httpx
from dotenv import load_dotenv

load_dotenv(".env")
KEY = os.environ["GEMINI_API_KEY"]
MODELS = {"small": "gemini-3.1-flash-lite", "large": "gemini-3.5-flash"}
PRICE = {"small": (0.25, 1.50), "large": (1.50, 9.00)}  # USD per 1M tokens (input, output incl. thinking), list prices
URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
OUT = "results/run_results_gemini.jsonl"
MAX_TOKENS = 4096
SLEEP = 4.0
LETTERS = "ABCDEFGHIJ"
PRIORITY = ["mmlupro", "mmlu", "gsm8k", "math"]  # run order: most headroom per dollar first

PILOT = None
BUDGET = None
tiers = []
for a in sys.argv[1:]:
    if a.startswith("--pilot="):
        PILOT = int(a.split("=")[1])
    elif a.startswith("--budget="):
        BUDGET = float(a.split("=")[1])
    else:
        tiers.append(a)
TIERS = tiers or list(MODELS)
for t in TIERS:
    if t not in MODELS:
        sys.exit(f"unknown tier {t}, use: {list(MODELS)}")

with open("data/benchmark_v2.json") as f:
    rows = json.load(f)
random.Random(7).shuffle(rows)
if PILOT:
    seen = defaultdict(int)
    keep = []
    for r in rows:
        if seen[r["source"]] < PILOT:
            seen[r["source"]] += 1
            keep.append(r)
    rows = keep
by_id = {r["id"]: r for r in rows}


class DailyQuota(Exception):
    pass


class Overloaded(RuntimeError):
    pass


def retry_delay(j, text):
    for d in (j.get("error", {}).get("details") or []):
        v = d.get("retryDelay")
        if v:
            m = re.match(r"([\d.]+)s", v)
            if m:
                return float(m.group(1))
    m = re.search(r"retry in ([\d.]+)s", text)
    return float(m.group(1)) if m else 60.0


def build_prompt(row):
    if row["source"] in ("mmlu", "mmlupro"):
        c = row["choices"]
        opts = "\n".join(f"{LETTERS[i]}. {c[i]}" for i in range(len(c)))
        ls = list(LETTERS[:len(c)])
        listing = ", ".join(ls[:-1]) + ", or " + ls[-1]
        return f"Question: {row['question']}\n{opts}\n\nAnswer with just the letter ({listing})."
    return (f"{row['question']}\n\nSolve step by step, then on the final line write exactly:\n"
            "Answer: <number>")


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


def parse_number(text):
    m = re.search(r"Answer:\s*\$?(-?[\d,]+\.?\d*)", text)
    val = m.group(1) if m else (re.findall(r"-?[\d,]+\.?\d*", text) or [None])[-1]
    return val.replace(",", "").rstrip(".") if val else None


def is_correct(row, parsed):
    if parsed is None:
        return False
    if row["source"] in ("mmlu", "mmlupro"):
        return parsed == row["answer"]
    try:
        return abs(float(parsed) - float(row["answer"])) < 1e-4
    except ValueError:
        return False


def call(model, prompt):
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"maxOutputTokens": MAX_TOKENS}}
    errors = 0
    waits = 0
    while True:
        t0 = time.time()
        try:
            r = httpx.post(URL.format(model), headers={"x-goog-api-key": KEY}, json=body, timeout=180)
        except httpx.HTTPError:
            errors += 1
            if errors >= 3:
                raise
            time.sleep(5 * errors)
            continue
        dt = time.time() - t0
        try:
            j = r.json()
        except Exception:
            j = {}
        if r.status_code == 200:
            return j, dt
        full = str(j.get("error", {}).get("message"))
        if r.status_code == 429:
            qids = []
            for det in (j.get("error", {}).get("details") or []):
                for v in det.get("violations", []) or []:
                    qids.append(f"{v.get('quotaId') or v.get('quotaMetric')}={v.get('quotaValue')}")
            if qids:
                print(f"  429 quota: {sorted(set(qids))} | retryDelay {retry_delay(j, full):.0f}s", flush=True)
            if any("PerDay" in q for q in qids) or (not qids and "PerDay" in r.text):
                raise DailyQuota(full[:200])
            waits += 1
            if waits > 50:
                raise RuntimeError("HTTP 429 too many waits")
            wait = retry_delay(j, full)
            print(f"  429 on {model}: {full[:200]} | waiting {wait:.0f}s", flush=True)
            time.sleep(wait + 5)
            continue
        if r.status_code in (500, 502, 503, 504):
            errors += 1
            if errors >= 2:
                raise Overloaded(f"HTTP {r.status_code} {full[:200]}")
            time.sleep(30)
            continue
        if r.status_code in (400, 401, 403) and "API key" in full:
            sys.exit(f"api key rejected: {full[:120]}")
        raise RuntimeError(f"HTTP {r.status_code} {full[:200]}")


def load_latest():
    latest = {}
    if os.path.exists(OUT):
        with open(OUT) as f:
            for line in f:
                r = json.loads(line)
                latest[(r["id"], r["tier"])] = r
    return latest


def cost(tier, pt, ct):
    pi, po = PRICE[tier]
    return (pt * pi + ct * po) / 1e6


def summary():
    latest = load_latest()
    ok = {t: {rid for rid in by_id if (rid, t) in latest and "error" not in latest[(rid, t)]} for t in MODELS}
    errs = {t: sum(1 for rid in by_id if (rid, t) in latest and "error" in latest[(rid, t)]) for t in MODELS}
    common = set.intersection(*ok.values())
    print(f"\n--- summary: questions finished on both tiers: {len(common)} of {len(rows)} | errors {errs} ---")
    st = defaultdict(lambda: {"c": 0, "n": 0, "pt": 0, "at": 0, "th": 0, "tr": 0, "lat": 0.0, "mx": 0})
    for rid in common:
        for t in MODELS:
            r = latest[(rid, t)]
            s = st[(r["source"], t)]
            s["n"] += 1
            s["c"] += int(r["correct"])
            s["pt"] += r["prompt_tokens"]
            s["at"] += r["answer_tokens"]
            s["th"] += r["thinking_tokens"]
            s["tr"] += int(r["finish_reason"] == "MAX_TOKENS")
            s["lat"] += r["latency_s"]
            s["mx"] = max(s["mx"], r["completion_tokens"])
    tot = {t: {"c": 0, "n": 0, "cost": 0.0} for t in MODELS}
    for (src, t), s in sorted(st.items()):
        acc = s["c"] / s["n"]
        cst = cost(t, s["pt"], s["at"] + s["th"])
        print(f"{src:8s} {t:6s} acc={acc:.3f} ({s['c']}/{s['n']}) ptok={s['pt']} atok={s['at']} think={s['th']} "
              f"maxcomp={s['mx']} truncated={s['tr']} avg_lat={s['lat'] / s['n']:.1f}s cost=${cst:.4f}")
        tot[t]["c"] += s["c"]
        tot[t]["n"] += s["n"]
        tot[t]["cost"] += cst
    for t in MODELS:
        if tot[t]["n"]:
            print(f"TOTAL {t:6s} acc={tot[t]['c'] / tot[t]['n']:.3f} cost=${tot[t]['cost']:.4f} "
                  f"per_q=${tot[t]['cost'] / tot[t]['n']:.5f}")
    if tot["small"]["cost"] > 0:
        print(f"realized cost ratio large/small = {tot['large']['cost'] / tot['small']['cost']:.1f}x")


latest = load_latest()
with open(OUT, "a") as out_f:
    for tier in TIERS:
        model = MODELS[tier]
        todo = [r for r in rows if (r["id"], tier) not in latest or "error" in latest[(r["id"], tier)]]
        todo.sort(key=lambda r: PRIORITY.index(r["source"]) if r["source"] in PRIORITY else 99)
        spent = sum(cost(tier, v["prompt_tokens"], v["completion_tokens"]) for (i, t), v in latest.items()
                    if t == tier and "error" not in v)
        print(f"[{tier}] {len(todo)} to run, spent so far ${spent:.4f}, budget {BUDGET}", flush=True)
        overloaded = 0
        for n, row in enumerate(todo, 1):
            if BUDGET is not None and spent >= BUDGET:
                print(f"budget ${BUDGET} reached (spent ${spent:.4f}), stopping.", flush=True)
                break
            base = {"id": row["id"], "source": row["source"], "tier": tier, "model": model}
            try:
                j, dt = call(model, build_prompt(row))
                cand = (j.get("candidates") or [{}])[0]
                parts = cand.get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                if row["source"] in ("mmlu", "mmlupro"):
                    parsed = parse_letter(text, len(row["choices"]))
                else:
                    parsed = parse_number(text)
                u = j.get("usageMetadata", {})
                at, th = u.get("candidatesTokenCount", 0), u.get("thoughtsTokenCount", 0)
                record = dict(base, parsed_answer=parsed, true_answer=row["answer"],
                              correct=is_correct(row, parsed),
                              prompt_tokens=u.get("promptTokenCount", 0),
                              answer_tokens=at, thinking_tokens=th, completion_tokens=at + th,
                              finish_reason=cand.get("finishReason", "NO_CANDIDATE"),
                              latency_s=round(dt, 2))
            except DailyQuota as e:
                print(f"daily quota hit on {model}: {e}\nrerun tomorrow, it resumes where it stopped.", flush=True)
                summary()
                sys.exit(0)
            except Exception as e:
                record = dict(base, error=f"{type(e).__name__}: {str(e)[:200]}")
            if "error" not in record:
                spent += cost(tier, record["prompt_tokens"], record["completion_tokens"])
            out_f.write(json.dumps(record) + "\n")
            out_f.flush()
            print(f"[{tier}] {n}/{len(todo)} spent=${spent:.4f}", flush=True)
            if "Overloaded" in record.get("error", ""):
                overloaded += 1
                if overloaded >= 2:
                    print("model overloaded twice in a row, stopping. rerun later.", flush=True)
                    summary()
                    sys.exit(0)
                time.sleep(60)
            else:
                overloaded = 0
            time.sleep(SLEEP)

summary()
