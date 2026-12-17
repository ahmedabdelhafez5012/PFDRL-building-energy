# Energy-management metrics, DDPG (B2) vs rule-based (B1)

Median of per-seed % change (DDPG vs B1); p = paired Wilcoxon signed-rank; * = below the Bonferroni threshold 0.0125.

| Metric | residential (N = 10) | office (N = 10) | commercial (N = 10) | mixed-use (N = 10) |
|---|---|---|---|---|
| Cost (per episode) | -5.0% (p = 0.6953) | -3.5% (p = 0.1055) | -7.0% (p = 0.0020)* | -0.2% (p = 0.5566) |
| Grid import energy (kWh/day) | -35.5% (p = 0.0020)* | -9.5% (p = 0.0020)* | -12.4% (p = 0.0020)* | -7.3% (p = 0.0020)* |
| Daily peak import (kW) | -21.9% (p = 0.0020)* | -9.7% (p = 0.0137) | -4.9% (p = 0.8457) | -7.6% (p = 0.0137) |
| Load factor (mean/peak) (-) | -8.3% (p = 0.6953) | +1.6% (p = 0.7695) | -10.0% (p = 0.0020)* | +2.0% (p = 0.2324) |
| Import bought in high-price hours (%) | +8.9 pts (p = 0.0020)* | +4.6 pts (p = 0.0020)* | +4.3 pts (p = 0.0020)* | +4.8 pts (p = 0.0020)* |
| Grid export energy (kWh/day) | -0.2 kWh (p = 0.6250) | +0.8 kWh (p = 0.0039)* | +0.0 kWh (p = 0.0312) | +0.0 kWh (p = 1.0000) |
| Thermal discomfort (per episode) | +89.5% (p = 0.0020)* | -3.3% (p = 0.8457) | +19.1% (p = 0.1602) | +18.3% (p = 0.1934) |

Means per archetype (B1 -> DDPG):

- residential: peak 5.11 -> 3.90 kW; import 29.3 -> 19.6 kWh/day; load factor 0.236 -> 0.229
- office: peak 167.28 -> 151.75 kW; import 2579.1 -> 2329.6 kWh/day; load factor 0.641 -> 0.649
- commercial: peak 104.04 -> 103.39 kW; import 1616.9 -> 1410.7 kWh/day; load factor 0.647 -> 0.574
- mixed-use: peak 379.34 -> 348.02 kW; import 6469.2 -> 5935.0 kWh/day; load factor 0.707 -> 0.727
