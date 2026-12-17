# Load flexibility by archetype (from the data files)

| Archetype | HVAC share of load (%) | Controllable power (% of mean load) | Battery size (hours of mean load) | PV share (%) | Price spread (p95/p5) | High-price hours (%) | HVAC variability (CV) | H1 saving vs B1 (%) |
|---|---|---|---|---|---|---|---|---|
| residential | 27.36 | 596.18 | 15.65 | 8.84 | 3.82 | 16.67 | 0.94 | -0.6 |
| office | 45.00 | 77.00 | 2.00 | 0.00 | 3.82 | 16.67 | 0.42 | 3.1 |
| commercial | 35.44 | 71.27 | 2.00 | 0.00 | 3.82 | 16.67 | 0.63 | 7.0 |
| mixed-use | 33.86 | 70.31 | 2.00 | 0.00 | 3.82 | 16.67 | 0.51 | 2.5 |

Spearman rank correlation with the H1 saving (4 archetypes, descriptive only):

- HVAC share of load (%): rho = +0.80
- Controllable power (% of mean load): rho = -0.40
- Battery size (hours of mean load): rho = -0.80
- PV share (%): rho = -0.80
- Price spread (p95/p5): rho = +0.40
- High-price hours (%): rho = -0.80
- HVAC variability (CV): rho = -0.40
