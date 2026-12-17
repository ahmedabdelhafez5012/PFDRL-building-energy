# Energy-management metrics and load flexibility (thesis Section 6.9)

Script: `17_energy_and_flexibility.py` (no scipy needed).

Protocol: the H1 protocol of `02_extended_n_multiseed.py` (independent DDPG, 15 rounds x 3,000 steps,
warm-up 800, held-out evaluation seeds 9000+seed, 10 episodes of 96 steps), 10 seeds per archetype.
Every (seed, archetype) pair is seeded on its own (`200 + seed + 1000*k`, including Python's `random`),
so each seed is a new replicate of H1, not a repeat of the reported runs (whose replay sampling was unseeded).

Data: archetype files rebuilt with `data_loader.py` (HomeC, Kaggle) and `data_loader_office.py`,
`data_loader_commercial.py`, `data_loader_mixeduse.py` (BDG2 cleaned meters + weather, see DATA.md).
Check: rule-based (B1) costs equal the stored values in `results/ablation_b1_b4` exactly for residential,
office and commercial, and within 0.4% for mixed-use.

Reproduce:

    python 17_energy_and_flexibility.py --part flex
    python 17_energy_and_flexibility.py --part energy --n_seeds 10
    python 17_energy_and_flexibility.py --part report

Outputs in `results/energy_flex/`: `flexibility.md/.json` (Table 6.6), `energy_metrics.md` and
`energy_metrics_summary.json` (Table 6.5), and one `energy_seedNN_<archetype>.json` per run.

Main results (median per-seed change DDPG vs B1, paired Wilcoxon, Bonferroni 0.0125):
grid import -35.5% / -9.5% / -12.4% / -7.3% (residential / office / commercial / mixed-use, all p = 0.0020);
share of import in high-price hours +8.9 / +4.6 / +4.3 / +4.8 points (all p = 0.0020);
residential discomfort +89.5% (p = 0.0020). The residential battery holds 15.7 h of mean load
against 2.0 h in the other archetypes.
