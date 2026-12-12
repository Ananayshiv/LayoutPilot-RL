# LayoutPilot Live

A small transformer, trained from scratch with PPO, that arranges poster elements. It never sees a target
layout and never calls the scoring function while it works. It runs in the browser, so you can drag things
and watch the layout repair itself.

![One race: the policy finishes clean while both search methods get stuck](demo/race.gif)

*One race, picked because both searches fail on it. Averages are in the table below.*

**[Open the live demo](https://ananayshiv.github.io/LayoutPilot-RL/)**, or download [`LayoutPilot-Live.html`](LayoutPilot-Live.html) and open it. One file, no server, works offline.

In the demo you can:

- drag the photo or any box, or let the photo wander, and watch the policy adapt
- see the odds it gives each move, what each box attends to, and the critic's forecast of the final score
- pause, step through and rewind an episode
- add elements and photos, up to sizes it never trained on
- race it against greedy search, simulated annealing and the same network trained without lookahead

## Results

<!--RESULTS-->
1,000 held-out posters (500 for the larger sizes), averaged over 3 training runs. *Clean* means no overlap, photo subject fully visible and reading order correct.

| Method | Score checks per poster | Score | Clean, 3 to 6 elements | Clean, 7 to 8 (never trained) |
|---|---:|---:|---:|---:|
| **RL policy** | 0 | 0.953 | 83.0% | 45.3% |
| RL policy, best of 8 | 8 | 0.971 | 86.5% | 57.1% |
| Greedy search | 318 | 0.394 | 19.8% | 2.8% |
| Simulated annealing | 1,000 | 0.743 | 53.0% | 12.4% |
| Simulated annealing | 10,000 | 0.955 | 84.3% | 37.4% |
| Same network, gamma = 0 | 0 | 0.386 | 22.4% | 3.0% |

Clean rate by training run: 83.7%, 81.8%, 83.5%.
<!--/RESULTS-->

Full tables with intervals, including the sizes it never trained on: [`RESULTS.md`](RESULTS.md).

## What changed from the original LayoutPilot

| | Original (`layoutpilot/`) | This version (`showcase/`) |
|---|---|---|
| Target layout | Given in the observation, 3 templates | None. Every brief is random |
| Elements | Always 3 | 3 to 6 in training, tested up to 8 |
| Photo | Ignored | 1 or 2 subjects that must stay visible |
| Network | MLP on a fixed vector | Transformer with geometric attention bias |
| Time left | Missing from the observation | Included |
| Environment | One at a time in Python | 1,024 at once on the GPU |
| Search baseline | Greedy only | Greedy, and simulated annealing tuned per budget |

## How it works

- **State:** one token per element and per photo subject (position, size, role, time left).
- **Action:** move one element a small or large step in one of four directions, or do nothing. 40 moves per episode.
- **Reward:** change in score after each move, so the episode return is the total improvement.
- **Score:** 1.0 minus penalties for overlap, covering the photo subject, wrong reading order, poor alignment and
  scattered text, plus a fixed charge for each element that breaks a hard rule.
- **Training:** PPO-Clip with GAE, 20.5 million environment steps per run on a laptop RTX 3050.

## Reproduce

```bash
cd showcase
bash run_all.sh                       # 6 training runs; interrupted runs resume
python -m studio.evaluate             # writes results.json and RESULTS.md
python -m studio.export               # weights for the browser
node tests/parity.mjs                 # browser engine must match PyTorch
node demo/build.mjs                   # writes LayoutPilot-Live.html
python -m pytest tests/test_studio.py
```

## Limits

- The score is a hand-written rule set, not human judgement. A layout can score 1.0 and still look plain.
- Elements may touch, because the rules only forbid overlap. The demo draws a few pixels of padding.
- With 10,000 score checks, annealing matches the policy on the sizes it trained on.
- This score is cheap to compute, so fewer checks is not the same as faster. In the browser engine on one laptop
  (`node tests/timing.mjs`, 60 posters) the policy took about 0.25 s per poster, annealing with 3,000 checks about the
  same, and annealing with 10,000 about 0.85 s. Neither is optimised, and a smarter incremental score would speed up annealing.
- `gamma = 0` uses the main run's other hyperparameters, so its gap includes any tuning it would have benefited from.
- In the demo, changing the layout while the policy is moving is outside its training conditions.
- The first version of this score had no per-element charge, and the policy traded slivers of overlap for
  alignment. I added the charge after seeing that on development briefs, and all methods use the new score.
