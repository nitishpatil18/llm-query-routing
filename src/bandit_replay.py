import numpy as np
from sklearn.cluster import KMeans

SEED = 42
N_ORDERS = 100
K = 8
CAP = 4096
d = np.load("data/router_features_v2.npz", allow_pickle=True)
X, correct, cost, ctok = d["X"], d["correct"].astype(float), d["cost"], d["ctok"]
tiers = [str(t) for t in d["tiers"]]
S, L, P = tiers.index("small"), tiers.index("large"), tiers.index("premium")
n = len(X)
trunc = ctok[:, S] >= CAP
ARMS = ["small", "large", "premium", "cap-cascade"]
acc = np.stack([correct[:, S], correct[:, L], correct[:, P], np.where(trunc, correct[:, L], correct[:, S])], axis=1)
raw = np.stack([cost[:, S], cost[:, L], cost[:, P], cost[:, S] + np.where(trunc, cost[:, L], 0.0)], axis=1)
cn = raw / cost[:, L].mean()  # cost in units of always-large's average cost
ctx = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit_predict(X)

print(f"n={n}, contexts={K}, stream orders={N_ORDERS}")
for a, name in enumerate(ARMS):
    print(f"fixed {name:12} acc={acc[:, a].mean():.3f} cost={cn[:, a].mean():.2f}x-large")

a_s, a_l = acc[:, 0].mean(), acc[:, 1].mean()
c_s, c_l = cn[:, 0].mean(), cn[:, 1].mean()


def mix_acc(c):
    f = np.clip((c - c_s) / (c_l - c_s), 0, 1)
    return a_s + f * (a_l - a_s)


def run_ucb(order, lam, c):
    N = np.zeros((K, 4))
    M = np.zeros((K, 4))
    tot_a = tot_c = 0.0
    picks = np.zeros(4)
    for i in order:
        k = ctx[i]
        if (N[k] == 0).any():
            a = int(np.argmin(N[k]))
        else:
            a = int(np.argmax(M[k] + c * np.sqrt(2 * np.log(N[k].sum()) / N[k])))
        r = acc[i, a] - lam * cn[i, a]  # feedback only from the chosen arm
        N[k, a] += 1
        M[k, a] += (r - M[k, a]) / N[k, a]
        tot_a += acc[i, a]
        tot_c += cn[i, a]
        picks[a] += 1
    return tot_a / len(order), tot_c / len(order), picks / len(order)


rng = np.random.default_rng(SEED)
orders = [rng.permutation(n) for _ in range(N_ORDERS)]
print("\nCIs below reflect variation across stream orders only, not sampling uncertainty over questions.")
for lam in [0.25, 1.0]:
    util = acc.mean(0) - lam * cn.mean(0)
    best = int(np.argmax(util))
    print(f"\nlambda={lam}: best fixed arm in hindsight = {ARMS[best]} (utility {util[best]:.3f})")
    for c in [0.1, 0.5, 1.0]:
        res = [run_ucb(o, lam, c) for o in orders]
        A = np.array([r[0] for r in res])
        C = np.array([r[1] for r in res])
        Pk = np.mean([r[2] for r in res], axis=0)
        gap = A - mix_acc(C)
        lo, hi = np.percentile(gap, [2.5, 97.5])
        print(f"  UCB c={c}: acc={A.mean():.3f} cost={C.mean():.2f}x utility={(A - lam * C).mean():.3f} | vs random mix at same cost {100 * gap.mean():+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}] | picks " + ", ".join(f"{a}={p:.2f}" for a, p in zip(ARMS, Pk)))
