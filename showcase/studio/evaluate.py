"""Held-out evaluation: layout quality as a function of how many times the true score is queried.

    python -m studio.evaluate            # writes results.json and RESULTS.md
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from .env import is_clean, sample_briefs, score, to
from .model import Policy
from .search import anneal, greedy, policy_best_of
from .fullspeed import full_speed
from .train import VAL_SEED, play

TEST = {"3-6 elements (trained sizes)": (90_000, 1000, 3, 6), "7-8 elements (never trained)": (91_000, 500, 7, 8)}
BUDGETS = [100, 300, 1000, 3000, 10000]
SCHEDULES = [(1.5, 0.02), (0.5, 0.05), (0.5, 0.02), (0.5, 0.005), (0.15, 0.05), (0.15, 0.02), (0.15, 0.005)]


def load(path, dev):
    c = torch.load(path, map_location=dev, weights_only=False)
    m = Policy(**c["cfg"]).to(dev)
    m.load_state_dict(c["model"])
    return m.eval()


def ci(x, seed=0, n=2000):
    x = np.asarray(x)
    i = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    return [float(v) for v in np.quantile(x[i].mean(1), [0.025, 0.975])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--main", nargs="+", default=["runs/main_s0", "runs/main_s1", "runs/main_s2"])
    p.add_argument("--myopic", nargs="*", default=["runs/myopic_s0", "runs/myopic_s1", "runs/myopic_s2"])
    a = p.parse_args()
    full_speed()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # annealing gets its own schedule per budget, tuned on validation briefs
    val = sample_briefs(400, torch.Generator().manual_seed(VAL_SEED + 1))
    sched = {}
    for q in BUDGETS:
        trial = {s: score(anneal(copy.copy(val), min(q, 3000), torch.Generator().manual_seed(3), *s)).mean().item()
                 for s in SCHEDULES}
        sched[q] = max(trial, key=trial.get)
    out = {"annealing_schedules": {str(k): v for k, v in sched.items()}, "sets": {}}
    md = ["# Results", "", "Score 1.0 = no violation of any kind. **Clean** = no overlap, photo subject fully visible, "
          "correct reading order. **Queries** = calls to the true score per brief.", ""]
    for name, (seed, n, lo, hi) in TEST.items():
        s = to(sample_briefs(n, torch.Generator().manual_seed(seed), lo, hi), dev)
        rows, per = [], {}

        def add(label, ends, queries):
            sc = np.stack([score(e).cpu().numpy() for e in ends])
            cl = np.stack([is_clean(e).float().cpu().numpy() for e in ends])
            per[label] = (sc.mean(0), cl.mean(0))
            rows.append(dict(method=label, queries=queries, score=float(sc.mean()), clean=float(cl.mean()),
                             clean_ci=ci(cl.mean(0)), seeds=len(ends),
                             score_by_seed=[float(v) for v in sc.mean(1)], clean_by_seed=[float(v) for v in cl.mean(1)]))
            print(name, rows[-1]["method"], round(rows[-1]["score"], 4), round(rows[-1]["clean"], 4), flush=True)

        add("Start", [s], 0)
        g, q = greedy(s)
        add("Greedy search", [g], round(q.mean().item()))
        cpu = to(s, "cpu")
        for b in BUDGETS:
            add(f"Annealing {b:,}", [anneal(copy.copy(cpu), b, torch.Generator().manual_seed(11), *sched[b])], b)
        models = [load(Path(r) / "policy.pt", dev) for r in a.main]
        add("RL policy", [play(m, s) for m in models], 0)
        for k in (8, 32):
            add(f"RL policy, best of {k}", [policy_best_of(m, s, k, i) for i, m in enumerate(models)], k)
        if a.myopic:
            add("RL without lookahead (gamma = 0)", [play(load(Path(r) / "policy.pt", dev), s) for r in a.myopic], 0)
        cmp = {}
        for other in per:
            if other not in ("RL policy", "Start"):
                d = [per["RL policy"][j] - per[other][j] for j in (0, 1)]
                cmp[other] = dict(score=float(d[0].mean()), score_ci=ci(d[0]), clean=float(d[1].mean()), clean_ci=ci(d[1]))
        out["sets"][name] = dict(n=n, rows=rows, policy_minus=cmp)
        md += [f"## {name}, {n} held-out briefs", "", "| Method | Score queries | Score | Clean layouts (95% CI) |", "|---|---:|---:|---:|"]
        md += [f"| {r['method']}{' (%d seeds)' % r['seeds'] if r['seeds'] > 1 else ''} | {r['queries']:,} | {r['score']:.3f} | {r['clean']:.1%} "
               f"({r['clean_ci'][0]:.1%} to {r['clean_ci'][1]:.1%}) |" for r in rows]
        md += ["", "RL policy (zero queries) minus each method, paired over briefs:", "",
               "| Compared with | Δ score (95% CI) | Δ clean (95% CI) |", "|---|---:|---:|"]
        md += [f"| {k} | {v['score']:+.3f} [{v['score_ci'][0]:+.3f}, {v['score_ci'][1]:+.3f}] | "
               f"{v['clean']:+.1%} [{v['clean_ci'][0]:+.1%}, {v['clean_ci'][1]:+.1%}] |" for k, v in cmp.items()] + [""]
    md += ["Intervals resample briefs after averaging over training seeds; they do not include seed-to-seed variation. "
           "Annealing's temperature schedule was tuned per budget on separate validation briefs (the 10,000 budget reuses the 3,000-query tuning). "
           "The score is a hand-written geometric rule set, not a human judgement of design."]
    Path("results.json").write_text(json.dumps(out, indent=1))
    Path("RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
