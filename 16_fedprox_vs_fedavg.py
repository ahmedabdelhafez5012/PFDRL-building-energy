"""Hypothesis H4 re-tested with the proximal term actually applied.

The original H4 test (multi_seed_h4_test.py) compared two runs of the same procedure,
because its FedProx arm applied no proximal term (thesis Limitation L10 (i)).
The corrective multi-building experiments (exp_multi.py) already train the
federation within each archetype as true FedProx: actor and critic averaged,
with a parameter-space proximal term mu = 0.05 in local training ("fed_arch").

This script adds the matching FedAvg arm ("fedavg_arch"): identical seeds,
buildings, budget and evaluation, with the proximal term switched off.
The only difference between the two arms is the proximal term, so the paired
comparison is a clean test of H4 in this setting.

Usage (from the project folder, same data as exp_multi.py):
    python 16_fedprox_vs_fedavg.py --mode train --n_seeds 24 --data_frac 0.2
    python 16_fedprox_vs_fedavg.py --mode analyze
Optional sensitivity arm with a stronger proximal term:
    python 16_fedprox_vs_fedavg.py --mode train --n_seeds 8 --data_frac 0.2 --mu_extra 0.5
"""
import argparse, glob, json, math, os, sys, types
import numpy as np


# ---- statistics without scipy (some Windows Application Control policies block scipy's DLLs)
def _wilcoxon_p(x, y):
    """two-sided Wilcoxon signed-rank p-value; exact when n <= 50 without ties (as scipy), else normal."""
    d = np.asarray(x, float) - np.asarray(y, float); d = d[d != 0]; n = len(d)
    if n == 0: return 1.0
    a = np.abs(d); order = np.argsort(a); ranks = np.empty(n); i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    wp = float(ranks[d > 0].sum()); ties = len(np.unique(a)) < n
    if n <= 50 and not ties:
        top = n * (n + 1) // 2; cnt = np.zeros(top + 1); cnt[0] = 1
        for k in range(1, n + 1): cnt[k:] = cnt[k:] + cnt[:-k].copy() if k <= top else cnt[k:]
        cdf = np.cumsum(cnt) / 2.0 ** n; w = int(round(min(wp, top - wp)))
        return float(min(1.0, 2 * cdf[w]))
    _, tc = np.unique(a, return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - (tc ** 3 - tc).sum() / 48
    z = (wp - n * (n + 1) / 4) / math.sqrt(var)
    return float(math.erfc(abs(z) / math.sqrt(2)))


def _betai(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    def cf(a, b, x):
        qab, qap, qam = a + b, a + 1, a - 1; c, dd = 1.0, 1 - qab * x / qap
        dd = 1 / (dd if abs(dd) > 1e-30 else 1e-30); h = dd
        for m in range(1, 300):
            m2 = 2 * m; aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            dd = 1 + aa * dd; dd = 1 / (dd if abs(dd) > 1e-30 else 1e-30); c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30; h *= dd * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            dd = 1 + aa * dd; dd = 1 / (dd if abs(dd) > 1e-30 else 1e-30); c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
            de = dd * c; h *= de
            if abs(de - 1) < 1e-12: break
        return h
    return bt * cf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * cf(b, a, 1 - x) / b


def _t_ppf(p, df):
    """quantile of Student's t (p > 0.5) by bisection on its CDF."""
    cdf = lambda t: 1 - 0.5 * _betai(df / 2, 0.5, df / (df + t * t))
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < p else (lo, mid)
    return (lo + hi) / 2


try:
    from scipy.stats import wilcoxon as _sw
    def wilcoxon_p(x, y): return float(_sw(x, y).pvalue)
except Exception:
    print("note: scipy unavailable, using the built-in Wilcoxon test", flush=True)
    wilcoxon_p = _wilcoxon_p
    class _R:
        def __init__(self, p): self.pvalue = p
    stub = types.ModuleType("scipy.stats"); stub.wilcoxon = lambda x, y, **k: _R(_wilcoxon_p(x, y))
    pkg = types.ModuleType("scipy"); pkg.stats = stub
    sys.modules["scipy"] = pkg; sys.modules["scipy.stats"] = stub

import exp_multi as M

ALPHA_BONF = 0.05 / 4  # four archetypes


def run_group_condition(cl, seed, R, steps, norm, prox, mu=None):
    old = M.MU_PROX
    if mu is not None:
        M.MU_PROX = mu
    try:
        res = {}
        for a in sorted(set(c["arch"] for c in cl)):
            grp = [c for c in cl if c["arch"] == a]
            ags, _ = M.train_group(grp, seed, R, steps, norm, prox, len(grp) > 1)
            for c, ag in zip(grp, ags):
                cost, disc = M.ev(ag, c["path"], seed)
                res[c["arch"] + "|" + c["id"]] = {"cost": cost, "disc": disc}
        return res
    finally:
        M.MU_PROX = old


def paired(x, y):
    """mean paired % change of x relative to y, Wilcoxon p, 90% CI of the % change (t-interval)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = 100 * (x - y) / y
    p = wilcoxon_p(x, y) if len(x) >= 6 and np.any(x != y) else float("nan")
    half = _t_ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return float(d.mean()), float(p), (float(d.mean() - half), float(d.mean() + half))


def analyze(folder):
    d = M.load(folder)
    arms = [k for k in ("fedavg_arch",) + tuple(sorted(c for c in d if c.startswith("fedprox") and c.endswith("_arch"))) if k in d]
    if "fed_arch" not in d or not arms:
        print("need fed_arch and fedavg_arch results in", folder); return
    keys = sorted(next(iter(d["fed_arch"].values())).keys())
    archs = sorted(set(k.split("|")[0] for k in keys))
    lines = ["# H4 re-test: FedProx (proximal term applied) vs FedAvg", "",
             "Folder: %s. Positive values mean the first arm is higher (worse for cost)." % folder,
             "Bonferroni threshold for four archetypes: p < %.4f. Equivalence margin: +/-2%% (90%% CI inside it)." % ALPHA_BONF, ""]
    for arm in arms:
        ss = sorted(set(d["fed_arch"]) & set(d[arm]))
        lines += ["## fed_arch (FedProx, mu=%.2f) vs %s, n = %d seeds" % (M.MU_PROX, arm, len(ss)), "",
                  "| Archetype | Cost change | p | 90% CI | Equivalent within 2%? | Discomfort change | p |", "|---|---|---|---|---|---|---|"]
        for a in archs + ["ALL"]:
            ks = [k for k in keys if a == "ALL" or k.startswith(a + "|")]
            cx = [np.mean([d["fed_arch"][s][k]["cost"] for k in ks]) for s in ss]
            cy = [np.mean([d[arm][s][k]["cost"] for k in ks]) for s in ss]
            qx = [np.mean([d["fed_arch"][s][k]["disc"] for k in ks]) for s in ss]
            qy = [np.mean([d[arm][s][k]["disc"] for k in ks]) for s in ss]
            m, p, ci = paired(cx, cy); mq, pq, _ = paired(qx, qy)
            eq = "yes" if -2 < ci[0] and ci[1] < 2 else "no"
            lines.append("| %s | %+.2f%% | %.4f | [%+.2f%%, %+.2f%%] | %s | %+.1f%% | %.4f |" % (a, m, p, ci[0], ci[1], eq, mq, pq))
        lines.append("")
        if "indep" in d:
            ss2 = sorted(set(d["indep"]) & set(d[arm]))
            lines += ["### %s vs independent training (n = %d)" % (arm, len(ss2)), "", "| Archetype | Cost change | p |", "|---|---|---|"]
            for a in archs + ["ALL"]:
                ks = [k for k in keys if a == "ALL" or k.startswith(a + "|")]
                x = [np.mean([d[arm][s][k]["cost"] for k in ks]) for s in ss2]
                y = [np.mean([d["indep"][s][k]["cost"] for k in ks]) for s in ss2]
                m, p, _ = paired(x, y); lines.append("| %s | %+.2f%% | %.4f |" % (a, m, p))
            lines.append("")
    txt = "\n".join(lines); print(txt)
    out = os.path.join("results", "H4_fedprox_true.md")
    open(out, "w", encoding="utf-8").write(txt + "\n"); print("\nsaved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="train", choices=["train", "analyze"])
    ap.add_argument("--k", type=int, default=3); ap.add_argument("--n_seeds", type=int, default=24)
    ap.add_argument("--rounds", type=int, default=10); ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--data_frac", type=float, default=0.2)
    ap.add_argument("--mu_extra", type=float, default=None, help="also train FedProx with this mu (sensitivity arm)")
    a = ap.parse_args()
    folder = os.path.join(M.OUT, "frac%g" % a.data_frac)
    if a.mode == "analyze":
        return analyze(folder)
    M.lazy(); cl = M.clients(a.k); norm = M.get_norm(cl)
    steps = max(100, int(round(a.steps * a.data_frac))); os.makedirs(folder, exist_ok=True)
    print("clients:", [(c["arch"], c["id"]) for c in cl], flush=True)
    for seed in range(a.n_seeds):
        todo = [("fed_arch", True, None), ("fedavg_arch", False, None)]
        if a.mu_extra is not None:
            todo.append(("fedprox%g_arch" % a.mu_extra, True, a.mu_extra))
        for name, prox, mu in todo:
            p = os.path.join(folder, "%s_s%d.json" % (name, seed))
            if os.path.exists(p): continue          # existing fed_arch runs are reused, not repeated
            print("seed", seed, name, flush=True)
            json.dump(run_group_condition(cl, seed, a.rounds, steps, norm, prox, mu), open(p, "w"))
    analyze(folder)


if __name__ == "__main__":
    main()
