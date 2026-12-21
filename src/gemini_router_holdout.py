import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

PRICE = {"small": (0.25, 1.50), "large": (1.50, 9.00)}  # USD per 1M tokens (input, output incl. thinking), list prices
SCOPE = ("mmlu", "mmlupro")
SEEN_N = 135  # first 135 in-scope questions by file position of their first successful large record
FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5]
B = 2000

d = np.load("data/router_features_v2.npz", allow_pickle=True)
X = d["X"]
ids = [str(i) for i in d["ids"]]
srcs = [str(s) for s in d["sources"]]

latest, first_large, seen_order = {}, [], set()
with open("results/run_results_gemini.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if "error" in r:
            continue
        latest[(r["id"], r["tier"])] = r
        if r["tier"] == "large" and r["source"] in SCOPE and r["id"] not in seen_order:
            seen_order.add(r["id"])
            first_large.append(r["id"])
seen = set(first_large[:SEEN_N])


def cost(tier, r):
    pi, po = PRICE[tier]
    return (r["prompt_tokens"] * pi + r["completion_tokens"] * po) / 1e6


ix, rid, cs, cl, ps, pl = [], [], [], [], [], []
for i, q in enumerate(ids):
    s, l = latest.get((q, "small")), latest.get((q, "large"))
    if s and l and srcs[i] in SCOPE:
        ix.append(i)
        rid.append(q)
        cs.append(int(s["correct"]))
        cl.append(int(l["correct"]))
        ps.append(cost("small", s))
        pl.append(cost("large", l))
ix, cs, cl, ps, pl = (np.array(a) for a in (ix, cs, cl, ps, pl))
Xf = X[ix]
n = len(ix)
tr = np.array([q in seen for q in rid])
te = ~tr
print(f"questions finished on both models: {n} | train (seen) {tr.sum()} | test (later) {te.sum()}")
if tr.sum() != SEEN_N:
    sys.exit("seen set size does not match, stop")
print(f"test set: always-small acc={cs[te].mean():.3f} always-large acc={cl[te].mean():.3f}")


def table(score, cs, cl, ps, pl, label):
    n = len(cs)
    rng = np.random.default_rng(42)
    boot = rng.integers(0, n, size=(B, n))
    full = np.arange(n)[None, :]

    def metrics(route, ixs):
        acc_r = np.where(route, cl, cs)[ixs].mean(1)
        cost_r = np.where(route, pl, ps)[ixs].sum(1)
        cs_m, cl_m = cs[ixs].mean(1), cl[ixs].mean(1)
        cs_c, cl_c = ps[ixs].sum(1), pl[ixs].sum(1)
        q = (cost_r - cs_c) / (cl_c - cs_c)
        return acc_r, cost_r, cs_m + q * (cl_m - cs_m)

    print(f"\n--- {label} (n={n}, AUC for small-correct={roc_auc_score(cs, score):.3f}) ---")
    for p in FRACTIONS:
        k = max(1, round(p * n))
        route = np.zeros(n, dtype=bool)
        route[np.argsort(score)[:k]] = True
        acc_r, cost_r, acc_mix = metrics(route, full)
        b_acc, _, b_mix = metrics(route, boot)
        lo, hi = np.percentile(b_acc - b_mix, [2.5, 97.5])
        gap = (acc_r[0] - acc_mix[0]) * 100
        flag = "beats mix" if lo > 0 else ("below mix" if hi < 0 else "not distinguishable")
        print(f"{int(p * 100):3d}% routed={k:3d} acc={acc_r[0]:.3f} cost={cost_r[0] / pl.sum():.2f}x-large "
              f"mix_acc={acc_mix[0]:.3f} gap={gap:+.1f} pts CI[{lo * 100:+.1f},{hi * 100:+.1f}] {flag}")


# A: frozen test. fit once on the seen questions, score the later ones.
if len(set(cs[tr])) < 2:
    sys.exit("train labels have one class, stop")
m = LogisticRegression(C=1.0, max_iter=1000).fit(Xf[tr], cs[tr])
score_frozen = m.predict_proba(Xf[te])[:, 1]
table(score_frozen, cs[te], cl[te], ps[te], pl[te], "A. frozen router: fit on 135 seen, scored on 140 later")

# B: post-hoc comparison. out-of-fold scores over all questions (as in gemini_eval.py), restricted to the later questions.
score_oof = np.zeros(n)
for seed in range(5):
    for a, b in KFold(5, shuffle=True, random_state=seed).split(Xf):
        if len(set(cs[a])) < 2:
            score_oof[b] += cs[a].mean() / 5
        else:
            mm = LogisticRegression(C=1.0, max_iter=1000).fit(Xf[a], cs[a])
            score_oof[b] += mm.predict_proba(Xf[b])[:, 1] / 5
table(score_oof[te], cs[te], cl[te], ps[te], pl[te], "B. post-hoc: out-of-fold over all 275, restricted to the 140 later")

print("\nnotes: A trains on labels of the 135 seen questions only; nothing is tuned on the 140.")
print("the split is by when large results existed, not pre-registered. bootstrap resamples questions only.")
print("cost is list price for tokens used (answer + thinking), not what the free tier billed.")
