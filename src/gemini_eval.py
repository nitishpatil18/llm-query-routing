import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

PRICE = {"small": (0.25, 1.50), "large": (1.50, 9.00)}  # USD per 1M tokens (input, output incl. thinking), list prices
SCOPE = ("mmlu", "mmlupro")  # sources with large-model results so far
FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5]
B = 2000

d = np.load("data/router_features_v2.npz", allow_pickle=True)
X = d["X"]
ids = [str(i) for i in d["ids"]]
srcs = [str(s) for s in d["sources"]]

latest = {}
with open("results/run_results_gemini.jsonl") as f:
    for line in f:
        r = json.loads(line)
        latest[(r["id"], r["tier"])] = r


def cost(tier, r):
    pi, po = PRICE[tier]
    return (r["prompt_tokens"] * pi + r["completion_tokens"] * po) / 1e6


ix, cs, cl, ps, pl, sc = [], [], [], [], [], []
for i, rid in enumerate(ids):
    s, l = latest.get((rid, "small")), latest.get((rid, "large"))
    if s and l and "error" not in s and "error" not in l and srcs[i] in SCOPE:
        ix.append(i)
        cs.append(int(s["correct"]))
        cl.append(int(l["correct"]))
        ps.append(cost("small", s))
        pl.append(cost("large", l))
        sc.append(srcs[i])
ix, cs, cl, ps, pl, sc = (np.array(a) for a in (ix, cs, cl, ps, pl, sc))
n = len(ix)
if n < 20:
    sys.exit(f"only {n} finished questions in scope, need at least 20")

print(f"scope: {', '.join(SCOPE)} | questions finished on both models: {n}")
if n < 100:
    print(f"WARNING: n={n} is small. this run only checks the script, it is not a result.")

print("\n--- per source ---")
for s in SCOPE:
    m = sc == s
    if m.any():
        print(f"{s:8s} n={m.sum():3d} small acc={cs[m].mean():.3f} large acc={cl[m].mean():.3f} "
              f"small ${ps[m].mean():.5f}/q large ${pl[m].mean():.5f}/q ratio={pl[m].sum() / ps[m].sum():.1f}x")
print(f"ALL      n={n:3d} small acc={cs.mean():.3f} large acc={cl.mean():.3f} "
      f"small ${ps.mean():.5f}/q large ${pl.mean():.5f}/q ratio={pl.sum() / ps.sum():.1f}x")

print("\n--- headroom ---")
gain = int(((cs == 0) & (cl == 1)).sum())
loss = int(((cs == 1) & (cl == 0)).sum())
both_right = int(((cs == 1) & (cl == 1)).sum())
both_wrong = int(((cs == 0) & (cl == 0)).sum())
print(f"small wrong, large right: {gain} | small right, large wrong: {loss} | both right: {both_right} | both wrong: {both_wrong}")
orc_cost = np.where((cs == 0) & (cl == 1), pl, ps).sum()
print(f"oracle (cheapest correct model): acc={np.maximum(cs, cl).mean():.3f} "
      f"cost={orc_cost / pl.sum():.3f}x of always-large")

# out-of-fold P(small correct), averaged over 5 different fold splits
Xf = X[ix]
score = np.zeros(n)
for seed in range(5):
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(Xf):
        if len(set(cs[tr])) < 2:
            score[te] += cs[tr].mean() / 5
        else:
            m = LogisticRegression(C=1.0, max_iter=1000).fit(Xf[tr], cs[tr])
            score[te] += m.predict_proba(Xf[te])[:, 1] / 5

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


print("\n--- learned router vs random mix at the same cost (escalate the lowest P(small correct) first) ---")
for p in FRACTIONS:
    k = max(1, round(p * n))
    route = np.zeros(n, dtype=bool)
    route[np.argsort(score)[:k]] = True
    acc_r, cost_r, acc_mix = metrics(route, full)
    b_acc, _, b_mix = metrics(route, boot)
    lo, hi = np.percentile(b_acc - b_mix, [2.5, 97.5])
    orc = np.zeros(n, dtype=bool)
    orc[np.argsort(-(cl - cs), kind="stable")[:k]] = True
    o_acc = metrics(orc, full)[0][0]
    gap = (acc_r[0] - acc_mix[0]) * 100
    flag = "beats mix" if lo > 0 else ("below mix" if hi < 0 else "not distinguishable")
    print(f"{int(p * 100):3d}% routed={k:3d} acc={acc_r[0]:.3f} cost={cost_r[0] / pl.sum():.2f}x-large "
          f"mix_acc={acc_mix[0]:.3f} gap={gap:+.1f} pts CI[{lo * 100:+.1f},{hi * 100:+.1f}] {flag} | oracle_acc={o_acc:.3f}")

print("\nnotes: scores are out-of-fold; the bootstrap resamples questions only (router decisions are fixed);")
print("cost is list price for tokens actually used (answer + thinking), not what the free tier billed.")
