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
| RL policy (3 seeds) | 0 | 0.953 | 83.0% (80.7% to 85.1%) |
| RL policy, best of 8 (3 seeds) | 8 | 0.971 | 86.5% (84.4% to 88.6%) |
| RL policy, best of 32 (3 seeds) | 32 | 0.974 | 87.3% (85.3% to 89.3%) |
| RL without lookahead (gamma = 0) (3 seeds) | 0 | 0.386 | 22.4% (20.0% to 25.0%) |

RL policy (zero queries) minus each method, paired over briefs:

| Compared with | Δ score (95% CI) | Δ clean (95% CI) |
|---|---:|---:|
| Greedy search | +0.559 [+0.533, +0.583] | +63.2% [+60.3%, +66.1%] |
| Annealing 100 | +0.625 [+0.601, +0.650] | +66.8% [+63.9%, +69.5%] |
| Annealing 300 | +0.432 [+0.410, +0.455] | +53.0% [+50.0%, +55.9%] |
| Annealing 1,000 | +0.210 [+0.192, +0.228] | +30.0% [+27.1%, +33.0%] |
| Annealing 3,000 | +0.068 [+0.058, +0.078] | +11.9% [+9.5%, +14.2%] |
| Annealing 10,000 | -0.002 [-0.007, +0.003] | -1.3% [-2.9%, +0.4%] |
| RL policy, best of 8 | -0.019 [-0.021, -0.017] | -3.5% [-4.3%, -2.8%] |
| RL policy, best of 32 | -0.022 [-0.024, -0.019] | -4.3% [-5.2%, -3.5%] |
| RL without lookahead (gamma = 0) | +0.567 [+0.543, +0.591] | +60.6% [+57.7%, +63.2%] |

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
| RL policy (3 seeds) | 0 | 0.839 | 45.3% (41.5% to 49.1%) |
| RL policy, best of 8 (3 seeds) | 8 | 0.904 | 57.1% (53.0% to 61.0%) |
| RL policy, best of 32 (3 seeds) | 32 | 0.917 | 59.8% (55.7% to 63.8%) |
| RL without lookahead (gamma = 0) (3 seeds) | 0 | 0.261 | 3.0% (1.8% to 4.3%) |

RL policy (zero queries) minus each method, paired over briefs:

| Compared with | Δ score (95% CI) | Δ clean (95% CI) |
|---|---:|---:|
| Greedy search | +0.523 [+0.501, +0.547] | +42.5% [+38.6%, +46.4%] |
| Annealing 100 | +0.729 [+0.707, +0.750] | +44.5% [+40.7%, +48.3%] |
| Annealing 300 | +0.508 [+0.486, +0.530] | +40.5% [+36.7%, +44.3%] |
| Annealing 1,000 | +0.340 [+0.318, +0.361] | +32.9% [+28.9%, +36.8%] |
| Annealing 3,000 | +0.207 [+0.189, +0.225] | +24.7% [+20.9%, +28.7%] |
| Annealing 10,000 | +0.063 [+0.049, +0.079] | +7.9% [+4.2%, +11.7%] |
| RL policy, best of 8 | -0.065 [-0.071, -0.059] | -11.7% [-13.7%, -9.9%] |
| RL policy, best of 32 | -0.078 [-0.085, -0.071] | -14.5% [-16.7%, -12.3%] |
| RL without lookahead (gamma = 0) | +0.578 [+0.556, +0.601] | +42.3% [+38.4%, +46.1%] |

Intervals resample briefs after averaging over training seeds; they do not include seed-to-seed variation. Annealing's temperature schedule was tuned per budget on separate validation briefs (the 10,000 budget reuses the 3,000-query tuning). The score is a hand-written geometric rule set, not a human judgement of design.
