# H4 re-test: FedProx (proximal term applied) vs FedAvg

Folder: results/fed_multi\frac0.2. Positive values mean the first arm is higher (worse for cost).
Bonferroni threshold for four archetypes: p < 0.0125. Equivalence margin: +/-2% (90% CI inside it).

## fed_arch (FedProx, mu=0.05) vs fedavg_arch, n = 24 seeds

| Archetype | Cost change | p | 90% CI | Equivalent within 2%? | Discomfort change | p |
|---|---|---|---|---|---|---|
| commercial | +1.12% | 0.3596 | [-1.10%, +3.34%] | no | -25.9% | 0.0028 |
| mixed_use | +0.70% | 0.7469 | [-1.44%, +2.84%] | no | -5.2% | 0.2182 |
| office | +1.19% | 0.1515 | [-0.09%, +2.47%] | no | -17.8% | 0.0150 |
| residential | -0.53% | 0.5457 | [-3.98%, +2.93%] | no | +25.3% | 0.2292 |
| ALL | +0.79% | 0.5271 | [-0.88%, +2.46%] | no | -15.7% | 0.0229 |

### fedavg_arch vs independent training (n = 24)

| Archetype | Cost change | p |
|---|---|---|
| commercial | +0.40% | 0.5271 |
| mixed_use | +0.44% | 0.8334 |
| office | -0.47% | 0.8996 |
| residential | -2.85% | 0.1074 |
| ALL | +0.20% | 0.9888 |

