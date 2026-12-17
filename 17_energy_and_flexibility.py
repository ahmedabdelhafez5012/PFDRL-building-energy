"""
17_energy_and_flexibility.py
==============================================================================
Two additions for Chapter 6 (H1), using the SAME environment, data, agent and
training protocol as the reported H1 campaign (02_extended_n_multiseed.py:
15 rounds x 3,000 steps, warm-up 800, evaluation seeds 9000+seed, 10 held-out
episodes of 96 steps).

  --part flex     (seconds, no training)
      A load-flexibility profile of each archetype from its data file:
      HVAC share of load, controllable power, battery hours, PV share and
      price spread. It is set beside the H1 cost ratio of each archetype
      (results/extended_n/h1_results.json) to test the explanation that the
      residential archetype gains nothing because it has little flexible load.

  --part energy   (hours, CPU)
      Re-runs the H1 protocol for --n_seeds seeds and, on the same held-out
      episodes, logs energy-management metrics for DDPG (B2) and the
      rule-based controller (B1):
        grid import energy (kWh), daily peak import (kW), load factor,
        share of imported energy bought in high-price hours, export (kWh),
        cost and thermal discomfort.
      One JSON per seed and archetype is written, so it is safe to stop
      (Ctrl+C) and run the same command again: finished runs are skipped.
      Each (seed, archetype) pair has its own random seed, so archetypes can
      be run separately (--archetypes residential).

  --part report   (seconds)
      Paired Wilcoxon signed-rank tests DDPG vs B1 per archetype and metric,
      Bonferroni threshold 0.05/4 = 0.0125, median % change; writes
      results/energy_flex/energy_metrics.md and flexibility.md.

No scipy is needed (some Windows Application Control policies block its DLLs).

Run from the folder that holds environment.py and the data folder:
    python 17_energy_and_flexibility.py --part flex
    python 17_energy_and_flexibility.py --part energy --n_seeds 10
    python 17_energy_and_flexibility.py --part report
"""
import argparse, glob, json, math, os, random, time
import numpy as np

OUT = os.path.join("results", "energy_flex")
ARCHETYPES = [
    {"name": "residential", "path": "data/residential_archetype_15min.csv"},
    {"name": "office", "path": "data/office_archetype_15min.csv"},
    {"name": "commercial", "path": "data/commercial_archetype_15min.csv"},
    {"name": "mixed-use", "path": "data/mixeduse_archetype_15min.csv"},
]
ROUNDS_PER_SEED, STEPS_PER_ROUND, WARMUP_STEPS = 15, 3000, 800
BATCH_SIZE, EPISODE_LEN, EVAL_EPISODES = 128, 96, 10
HIGH_PRICE = 0.35          # same threshold the rule-based controller uses for "peak"
METRICS = [  # key, label, unit, lower_is_better
    ("cost", "Cost", "per episode", True),
    ("import_kwh", "Grid import energy", "kWh/day", True),
    ("peak_kw", "Daily peak import", "kW", True),
    ("load_factor", "Load factor (mean/peak)", "-", False),
    ("high_price_share", "Import bought in high-price hours", "%", True),
    ("export_kwh", "Grid export energy", "kWh/day", None),
    ("discomfort", "Thermal discomfort", "per episode", True),
]


# ---------------------------------------------------------------- statistics
def wilcoxon_p(x, y):
    """Two-sided Wilcoxon signed-rank p; exact for n <= 50 without ties, else normal approximation."""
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
        for k in range(1, n + 1): cnt[k:] = cnt[k:] + cnt[:-k].copy()
        cdf = np.cumsum(cnt) / 2.0 ** n; w = int(round(min(wp, top - wp)))
        return float(min(1.0, 2 * cdf[w]))
    _, tc = np.unique(a, return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - (tc ** 3 - tc).sum() / 48
    z = (wp - n * (n + 1) / 4) / math.sqrt(var)
    return float(math.erfc(abs(z) / math.sqrt(2)))


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def fmt_p(p):
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


# ---------------------------------------------------------------- part 1: flexibility
def part_flex():
    import pandas as pd
    from environment import BuildingEnergyEnv
    h1_path = os.path.join("results", "extended_n", "h1_results.json")
    h1 = json.load(open(h1_path)) if os.path.exists(h1_path) else {}
    rows = []
    for a in ARCHETYPES:
        if not os.path.exists(a["path"]):
            print(f"missing {a['path']}: {a['name']} skipped"); continue
        env = BuildingEnergyEnv(data_path=a["path"], episode_len=EPISODE_LEN, seed=0)
        df = env.df
        load = df["base_kw"] + df["hvac_kw"]
        mean_load = float(load.mean())
        r = {
            "archetype": a["name"],
            "mean_load_kw": mean_load,
            "hvac_share_pct": 100 * float(df["hvac_kw"].mean()) / mean_load,
            # HVAC can be moved by +-60% of nominal; battery by its max rate
            "controllable_power_pct": 100 * (0.6 * float(df["hvac_kw"].mean()) + env.ess_max_rate) / mean_load,
            "battery_hours": env.ess_capacity / mean_load,
            "pv_share_pct": 100 * float(df["pv_kw"].mean()) / mean_load,
            "price_spread_p95_p5": float(df["price"].quantile(0.95) / max(df["price"].quantile(0.05), 1e-9)),
            "high_price_hours_pct": 100 * float((df["price"] >= HIGH_PRICE).mean()),
            "hvac_cv": float(df["hvac_kw"].std() / max(df["hvac_kw"].mean(), 1e-9)),
        }
        if a["name"] in h1:
            v = np.asarray(h1[a["name"]], float)
            r["h1_cost_ratio_mean"] = float(v.mean())
            r["h1_saving_pct"] = 100 * (1 - float(v.mean()))
        rows.append(r)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, "flexibility.json"), "w"), indent=2)

    cols = [("hvac_share_pct", "HVAC share of load (%)"),
            ("controllable_power_pct", "Controllable power (% of mean load)"),
            ("battery_hours", "Battery size (hours of mean load)"),
            ("pv_share_pct", "PV share (%)"),
            ("price_spread_p95_p5", "Price spread (p95/p5)"),
            ("high_price_hours_pct", "High-price hours (%)"),
            ("hvac_cv", "HVAC variability (CV)")]
    lines = ["# Load flexibility by archetype (from the data files)", "",
             "| Archetype | " + " | ".join(c[1] for c in cols) + " | H1 saving vs B1 (%) |",
             "|" + "---|" * (len(cols) + 2)]
    for r in rows:
        lines.append(f"| {r['archetype']} | " + " | ".join(f"{r[c[0]]:.2f}" for c in cols)
                     + f" | {r.get('h1_saving_pct', float('nan')):.1f} |")
    if len(rows) >= 3 and all("h1_saving_pct" in r for r in rows):
        lines += ["", f"Spearman rank correlation with the H1 saving ({len(rows)} archetypes, descriptive only):", ""]
        sav = [r["h1_saving_pct"] for r in rows]
        for c in cols:
            lines.append(f"- {c[1]}: rho = {spearman([r[c[0]] for r in rows], sav):+.2f}")
    txt = "\n".join(lines)
    open(os.path.join(OUT, "flexibility.md"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


# ---------------------------------------------------------------- part 2: energy metrics
def eval_logged(policy, path, seed):
    """Runs the 10 held-out episodes and returns episode-mean metrics."""
    from environment import BuildingEnergyEnv
    env = BuildingEnergyEnv(data_path=path, episode_len=EPISODE_LEN, seed=seed)
    acc = {k: [] for k, *_ in METRICS}
    for _ in range(EVAL_EPISODES):
        s = env.reset(); done = False; t = env._t
        imp, exp_, cost, disc, hp = [], [], 0.0, 0.0, 0.0
        while not done:
            price = float(env.df["price"].iloc[env._t])
            s, r, done, info = env.step(policy(s, env))
            imp.append(info["grid_import_kw"]); exp_.append(info["grid_export_kw"])
            cost += info["cost"]; disc += info["discomfort"]
            if price >= HIGH_PRICE: hp += info["grid_import_kw"] * 0.25
        imp = np.asarray(imp); e_imp = float(imp.sum() * 0.25)
        acc["cost"].append(cost); acc["discomfort"].append(disc)
        acc["import_kwh"].append(e_imp); acc["export_kwh"].append(float(np.sum(exp_) * 0.25))
        acc["peak_kw"].append(float(imp.max()))
        acc["load_factor"].append(float(imp.mean() / imp.max()) if imp.max() > 0 else float("nan"))
        acc["high_price_share"].append(100 * hp / e_imp if e_imp > 0 else float("nan"))
    return {k: float(np.nanmean(v)) for k, v in acc.items()}


def part_energy(n_seeds, only=None):
    import torch
    from environment import BuildingEnergyEnv
    from ddpg_agent import DDPGAgent, ReplayBuffer
    from baseline_b1_rule_based import rule_based_action
    os.makedirs(OUT, exist_ok=True)

    def train_round(agent, env, buf, steps, warmup):
        s = env.reset()
        for i in range(steps):
            a = np.random.uniform(-1, 1, size=env.action_dim) if i < warmup else agent.act(s)
            s2, r, done, info = env.step(a)
            buf.push(s, a, r, s2, done); s = s2
            if len(buf) > BATCH_SIZE and i >= warmup:
                agent.train_step(buf.sample(BATCH_SIZE), personalisation_target=None, mu=1.0)
            if done: s = env.reset()

    chosen = [a for a in ARCHETYPES if not only or a["name"] in only]
    for seed in range(n_seeds):
        for k, a in enumerate(ARCHETYPES):
            if a not in chosen: continue
            f = os.path.join(OUT, f"energy_seed{seed:02d}_{a['name']}.json")
            if os.path.exists(f):
                print(f"seed {seed} {a['name']}: already done, skipped"); continue
            t0 = time.time()
            # each (seed, archetype) pair is seeded on its own, so archetypes can be run separately
            sd = 200 + seed + 1000 * k
            torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
            env = BuildingEnergyEnv(data_path=a["path"], episode_len=EPISODE_LEN, seed=seed)
            agent = DDPGAgent(env.state_dim, env.action_dim, noise_sigma=0.4,
                              noise_decay_steps=int(ROUNDS_PER_SEED * STEPS_PER_ROUND * 0.6))
            buf = ReplayBuffer()
            for rnd in range(ROUNDS_PER_SEED):
                train_round(agent, env, buf, STEPS_PER_ROUND, WARMUP_STEPS if rnd == 0 else 0)
            ddpg = eval_logged(lambda s, e: agent.act(s, explore=False), a["path"], 9000 + seed)
            b1 = eval_logged(lambda s, e: rule_based_action(s, e.price_scale), a["path"], 9000 + seed)
            json.dump({"DDPG": ddpg, "B1": b1}, open(f, "w"), indent=2)
            print(f"  seed {seed} {a['name']:11s} cost ratio {ddpg['cost'] / b1['cost']:.3f} | "
                  f"peak {b1['peak_kw']:.1f} -> {ddpg['peak_kw']:.1f} kW | "
                  f"import {b1['import_kwh']:.1f} -> {ddpg['import_kwh']:.1f} kWh | "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- part 3: report
def part_report():
    data = {}
    for f in glob.glob(os.path.join(OUT, "energy_seed*_*.json")):
        stem = os.path.basename(f)[len("energy_seed"):-len(".json")]
        sd, name = stem.split("_", 1)
        data.setdefault(name, {})[int(sd)] = json.load(open(f))
    if not data:
        print("No energy_seed*.json files yet: run --part energy first."); return
    present = [a for a in ARCHETYPES if a["name"] in data]
    n = min(len(data[a["name"]]) for a in present)
    lines = ["# Energy-management metrics, DDPG (B2) vs rule-based (B1)", "",
             "Median of per-seed % change (DDPG vs B1); p = paired Wilcoxon signed-rank; "
             "* = below the Bonferroni threshold 0.0125.", ""]
    hdr = "| Metric | " + " | ".join(f"{a['name']} (N = {len(data[a['name']])})" for a in present) + " |"
    lines += [hdr, "|" + "---|" * (len(present) + 1)]
    summary = {}
    for key, label, unit, _ in METRICS:
        cells = []
        for a in present:
            runs = [data[a["name"]][k] for k in sorted(data[a["name"]])]
            d = np.array([r["DDPG"][key] for r in runs], float)
            b = np.array([r["B1"][key] for r in runs], float)
            ok = np.isfinite(d) & np.isfinite(b)
            d, b = d[ok], b[ok]
            if key == "high_price_share":
                ch = float(np.median(d - b)); txt = f"{ch:+.1f} pts"
            elif key == "export_kwh":
                ch = float(np.median(d - b)); txt = f"{ch:+.1f} kWh"
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    pc = 100 * (d - b) / np.abs(b)
                ch = float(np.nanmedian(pc)); txt = f"{ch:+.1f}%"
            p = wilcoxon_p(d, b) if len(d) else float("nan")
            star = "*" if p < 0.0125 else ""
            cells.append(f"{txt} (p = {fmt_p(p)}){star}")
            summary.setdefault(a["name"], {})[key] = {"median_change": ch, "p": p,
                                                      "B1_mean": float(b.mean()), "DDPG_mean": float(d.mean())}
        lines.append(f"| {label} ({unit}) | " + " | ".join(cells) + " |")
    lines += ["", "Means per archetype (B1 -> DDPG):", ""]
    for a in present:
        s = summary[a["name"]]
        lines.append(f"- {a['name']}: peak {s['peak_kw']['B1_mean']:.2f} -> {s['peak_kw']['DDPG_mean']:.2f} kW; "
                     f"import {s['import_kwh']['B1_mean']:.1f} -> {s['import_kwh']['DDPG_mean']:.1f} kWh/day; "
                     f"load factor {s['load_factor']['B1_mean']:.3f} -> {s['load_factor']['DDPG_mean']:.3f}")
    txt = "\n".join(lines)
    open(os.path.join(OUT, "energy_metrics.md"), "w", encoding="utf-8").write(txt + "\n")
    json.dump(summary, open(os.path.join(OUT, "energy_metrics_summary.json"), "w"), indent=2)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["flex", "energy", "report"], required=True)
    ap.add_argument("--n_seeds", type=int, default=10)
    ap.add_argument("--archetypes", nargs="*", default=None,
                    help="e.g. --archetypes residential  (default: all four)")
    args = ap.parse_args()
    {"flex": part_flex, "report": part_report}.get(args.part, lambda: part_energy(args.n_seeds, args.archetypes))()
