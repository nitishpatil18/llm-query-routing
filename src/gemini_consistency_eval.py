import json
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

PRICE = {"small": (0.25, 1.50), "large": (1.50, 9.00)}  # USD per 1M tokens (input, output incl. thinking), list prices
SCOPE = ("mmlu", "mmlupro")
K = 4
SEEN_N = 135  # mc questions with a large result when the rule was first looked at (Dec 10)
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
assert MODE in ("all", "discovery", "confirm"), MODE
FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5]
THRESHOLDS = [1.0, 0.8, 0.6]  # escalate when the majority share is below this; fixed in advance, not tuned
B = 2000


def read_jsonl(path):
    out = []
    with open(path) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def cost(tier, r):
    pi, po = PRICE[tier]
    return (r["prompt_tokens"] * pi + r["completion_tokens"] * po) / 1e6


d = np.load("data/router_features_v2.npz", allow_pickle=True)
X = d["X"]
ids = [str(i) for i in d["ids"]]
srcs = [str(s) for s in d["sources"]]

latest = {}
first_ok = {}
for pos, r in enumerate(read_jsonl("results/run_results_gemini.jsonl")):
    latest[(r["id"], r["tier"])] = r
    if r["tier"] == "large" and "error" not in r and r["id"] not in first_ok:
        first_ok[r["id"]] = pos
samples = defaultdict(dict)
for r in read_jsonl("results/run_samples_gemini.jsonl"):
    if "error" not in r:
        samples[r["id"]][r["k"]] = r

src_of = dict(zip(ids, srcs))
mc_order = sorted((p, rid) for rid, p in first_ok.items() if src_of.get(rid) in SCOPE)
SEEN = {rid for _, rid in mc_order[:SEEN_N]}
rows = []
for i, rid in enumerate(ids):
    s, l = latest.get((rid, "small")), latest.get((rid, "large"))
    sm = samples.get(rid, {})
    if not (s and l) or "error" in s or "error" in l or srcs[i] not in SCOPE:
        continue
    if any(k not in sm for k in range(1, K + 1)):
        continue
    if MODE == "confirm" and rid in SEEN:
        continue
    if MODE == "discovery" and rid not in SEEN:
        continue
    answers = [str(s["parsed_answer"])] + [str(sm[k]["parsed_answer"]) for k in range(1, K + 1)]
    counts = Counter(answers)
    top = max(counts.values())
    winners = [a for a, c in counts.items() if c == top]
    vote = answers[0] if answers[0] in winners else winners[0]
    rows.append({
        "i": i, "cs": int(s["correct"]), "cl": int(l["correct"]),
        "ps": cost("small", s), "pl": cost("large", l),
        "samp": sum(cost("small", sm[k]) for k in range(1, K + 1)),
        "share": top / (K + 1), "mv": int(vote == str(s["true_answer"])),
    })

n = len(rows)
if n < 20:
    sys.exit(f"only {n} questions have the original answers, large results and all {K} samples; need at least 20")
ix = np.array([r["i"] for r in rows])
cs, cl, mv = (np.array([r[k] for r in rows]) for k in ("cs", "cl", "mv"))
ps, pl, samp, share = (np.array([r[k] for r in rows]) for k in ("ps", "pl", "samp", "share"))

print(f"mode={MODE} (seen set {len(SEEN)}): questions with large results and all {K} samples: {n}")
if n < 100:
    print(f"WARNING: n={n} is small, treat as a preview.")
print(f"always-small (single answer) acc={cs.mean():.3f} | small majority vote of {K + 1} acc={mv.mean():.3f} | always-large acc={cl.mean():.3f}")
print(f"sampling overhead = {samp.sum() / pl.sum() * 100:.1f}% of always-large cost; small call = {ps.sum() / pl.sum() * 100:.1f}%")

print("\n--- calibration: agreement among the 5 small answers vs the original answer ---")
for sh in sorted(set(share), reverse=True):
    m = share == sh
    print(f"majority share={sh:.1f} n={m.sum():3d} orig acc={cs[m].mean():.3f} vote acc={mv[m].mean():.3f} "
          f"large acc={cl[m].mean():.3f} small-wrong-large-right={int(((cs[m] == 0) & (cl[m] == 1)).sum())}")

# out-of-fold P(small correct) from embeddings, used only to break ties in the fraction table
Xf = X[ix]
emb = np.zeros(n)
for seed in range(5):
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(Xf):
        if len(set(cs[tr])) < 2:
            emb[te] += cs[tr].mean() / 5
        else:
            m = LogisticRegression(C=1.0, max_iter=1000).fit(Xf[tr], cs[tr])
            emb[te] += m.predict_proba(Xf[te])[:, 1] / 5

rng = np.random.default_rng(42)
boot = rng.integers(0, n, size=(B, n))
full = np.arange(n)[None, :]


def metrics(route, ok_small, ixs):
    acc_r = np.where(route, cl, ok_small)[ixs].mean(1)
    cost_r = (ps + samp + np.where(route, pl, 0.0))[ixs].sum(1)  # small x5 always paid, large only if escalated
    cs_m, cl_m = cs[ixs].mean(1), cl[ixs].mean(1)
    cs_c, cl_c = ps[ixs].sum(1), pl[ixs].sum(1)
    q = (cost_r - cs_c) / (cl_c - cs_c)
    return acc_r, cost_r, cs_m + q * (cl_m - cs_m)


def report(tag, route, ok_small):
    acc_r, cost_r, acc_mix = metrics(route, ok_small, full)
    b_acc, _, b_mix = metrics(route, ok_small, boot)
    lo, hi = np.percentile(b_acc - b_mix, [2.5, 97.5])
    flag = "beats mix" if lo > 0 else ("below mix" if hi < 0 else "not distinguishable")
    print(f"{tag:26s} routed={int(route.sum()):3d} ({route.mean() * 100:4.1f}%) acc={acc_r[0]:.3f} "
          f"cost={cost_r[0] / pl.sum():.2f}x-large mix_acc={acc_mix[0]:.3f} "
          f"gap={(acc_r[0] - acc_mix[0]) * 100:+.1f} pts CI[{lo * 100:+.1f},{hi * 100:+.1f}] {flag}")


print("\n--- thresholds fixed in advance (A = original answer kept, B = majority vote kept) ---")
for t in THRESHOLDS:
    route = share < t - 1e-9
    report(f"A share<{t}", route, cs)
    report(f"B share<{t}", route, mv)

print("\n--- fixed fraction escalated, lowest agreement first (ties broken by embedding score) ---")
rank = np.argsort(share + 1e-3 * emb, kind="stable")
for p in FRACTIONS:
    k = max(1, round(p * n))
    route = np.zeros(n, dtype=bool)
    route[rank[:k]] = True
    report(f"A top {int(p * 100)}%", route, cs)
    report(f"B top {int(p * 100)}%", route, mv)
    orc = np.zeros(n, dtype=bool)
    orc[np.argsort(-(cl - cs), kind="stable")[:k]] = True
    print(f"{'':26s} oracle ranking at this fraction: acc={metrics(orc, cs, full)[0][0]:.3f}")

print("\n--- exploratory: embedding + agreement in one logistic model (out-of-fold) ---")
zs = (share - share.mean()) / (share.std() + 1e-9)
Xc = np.hstack([Xf, zs[:, None]])
comb = np.zeros(n)
for seed in range(5):
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(Xc):
        if len(set(cs[tr])) < 2:
            comb[te] += cs[tr].mean() / 5
        else:
            m = LogisticRegression(C=1.0, max_iter=1000).fit(Xc[tr], cs[tr])
            comb[te] += m.predict_proba(Xc[te])[:, 1] / 5
rank_c = np.argsort(comb, kind="stable")
for p in FRACTIONS:
    k = max(1, round(p * n))
    route = np.zeros(n, dtype=bool)
    route[rank_c[:k]] = True
    report(f"C top {int(p * 100)}%", route, cs)

print("\nnotes: costs are list prices for tokens used (answer + thinking). the small model is paid 5 times on every")
print("question, large only when escalated. the mix baseline blends single small answers and large at equal total cost.")
print("the bootstrap resamples questions only; escalation decisions are fixed.")
