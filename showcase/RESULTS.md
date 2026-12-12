# Results

Score 1.0 = no violation of any kind. **Clean** = no overlap, photo subject fully visible, correct reading order. **Queries** = calls to the true score per brief.

## 3-6 elements (trained sizes), 1000 held-out briefs

| Method | Score queries | Score | Clean layouts (95% CI) |
|---|---:|---:|---:|
| Start | 0 | -0.531 | 1.1% (0.5% to 1.8%) |
| Greedy search | 318 | 0.394 | 19.8% (17.2% to 22.4%) |
| Annealing 100 | 100 | 0.327 | 16.2% (14.0% to 18.6%) |
| Annealing 300 | 300 | 0.520 | 30.0% (27.2% to 32.8%) |
| Annealing 1,000 | 1,000 | 0.743 | 53.0% (49.9% to 56.1%) |
| Annealing 3,000 | 3,000 | 0.884 | 71.1% (68.3% to 73.9%) |
| Annealing 10,000 | 10,000 | 0.955 | 84.3% (82.0% to 86.5%) |
| RL policy | 0 | 0.952 | 83.7% (81.2% to 85.9%) |
| RL policy, best of 8 | 8 | 0.971 | 87.0% (84.9% to 89.0%) |
| RL policy, best of 32 | 32 | 0.974 | 87.5% (85.4% to 89.5%) |
| RL without lookahead (gamma = 0) | 0 | 0.378 | 22.0% (19.3% to 24.7%) |

RL policy (zero queries) minus each method, paired over briefs:

| Compared with | Δ score (95% CI) | Δ clean (95% CI) |
|---|---:|---:|
| Greedy search | +0.558 [+0.533, +0.583] | +63.9% [+60.9%, +66.9%] |
| Annealing 100 | +0.625 [+0.600, +0.650] | +67.5% [+64.5%, +70.3%] |
| Annealing 300 | +0.431 [+0.410, +0.454] | +53.7% [+50.5%, +56.7%] |
| Annealing 1,000 | +0.209 [+0.191, +0.228] | +30.7% [+27.7%, +33.7%] |
| Annealing 3,000 | +0.068 [+0.057, +0.078] | +12.6% [+10.1%, +15.1%] |
| Annealing 10,000 | -0.003 [-0.009, +0.003] | -0.6% [-2.3%, +1.3%] |
| RL policy, best of 8 | -0.019 [-0.023, -0.016] | -3.3% [-4.4%, -2.3%] |
| RL policy, best of 32 | -0.022 [-0.026, -0.018] | -3.8% [-5.0%, -2.7%] |
| RL without lookahead (gamma = 0) | +0.574 [+0.548, +0.600] | +61.7% [+58.6%, +64.7%] |

## 7-8 elements (never trained), 500 held-out briefs

| Method | Score queries | Score | Clean layouts (95% CI) |
|---|---:|---:|---:|
| Start | 0 | -0.689 | 0.0% (0.0% to 0.0%) |
| Greedy search | 807 | 0.316 | 2.8% (1.4% to 4.4%) |
| Annealing 100 | 100 | 0.110 | 0.8% (0.2% to 1.6%) |
| Annealing 300 | 300 | 0.331 | 4.8% (3.0% to 6.8%) |
| Annealing 1,000 | 1,000 | 0.500 | 12.4% (9.6% to 15.4%) |
| Annealing 3,000 | 3,000 | 0.632 | 20.6% (17.2% to 24.4%) |
| Annealing 10,000 | 10,000 | 0.776 | 37.4% (33.2% to 41.6%) |
| RL policy | 0 | 0.834 | 45.0% (40.6% to 49.2%) |
| RL policy, best of 8 | 8 | 0.905 | 57.6% (53.2% to 61.8%) |
| RL policy, best of 32 | 32 | 0.916 | 60.8% (56.4% to 65.0%) |
| RL without lookahead (gamma = 0) | 0 | 0.254 | 2.2% (1.0% to 3.6%) |

RL policy (zero queries) minus each method, paired over briefs:

| Compared with | Δ score (95% CI) | Δ clean (95% CI) |
|---|---:|---:|
| Greedy search | +0.518 [+0.494, +0.544] | +42.2% [+37.8%, +46.4%] |
| Annealing 100 | +0.724 [+0.701, +0.748] | +44.2% [+39.8%, +48.4%] |
| Annealing 300 | +0.503 [+0.480, +0.526] | +40.2% [+35.8%, +44.4%] |
| Annealing 1,000 | +0.335 [+0.312, +0.358] | +32.6% [+28.0%, +37.0%] |
| Annealing 3,000 | +0.202 [+0.182, +0.222] | +24.4% [+19.8%, +29.0%] |
| Annealing 10,000 | +0.058 [+0.042, +0.076] | +7.6% [+3.2%, +11.8%] |
| RL policy, best of 8 | -0.071 [-0.081, -0.062] | -12.6% [-15.6%, -9.8%] |
| RL policy, best of 32 | -0.082 [-0.092, -0.072] | -15.8% [-19.2%, -12.8%] |
| RL without lookahead (gamma = 0) | +0.581 [+0.555, +0.606] | +42.8% [+38.4%, +47.0%] |

Intervals resample briefs after averaging over training seeds; they do not include seed-to-seed variation. Annealing's temperature schedule was tuned per budget on separate validation briefs (the 10,000 budget reuses the 3,000-query tuning). The score is a hand-written geometric rule set, not a human judgement of design.
