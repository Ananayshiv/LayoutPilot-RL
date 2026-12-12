"""Copy the headline numbers from results.json into README.md."""
import json
import re
from pathlib import Path

sets = list(json.loads(Path("results.json").read_text())["sets"].values())
a, b = ({r["method"]: r for r in s["rows"]} for s in sets)
names = {"RL policy": "**RL policy**", "RL policy, best of 8": "RL policy, best of 8", "Greedy search": "Greedy search",
         "Annealing 1,000": "Simulated annealing", "Annealing 10,000": "Simulated annealing",
         "RL without lookahead (gamma = 0)": "Same network, gamma = 0"}
rows = ["| Method | Score checks per poster | Score | Clean, 3 to 6 elements | Clean, 7 to 8 (never trained) |", "|---|---:|---:|---:|---:|"]
rows += [f"| {n} | {a[k]['queries']:,} | {a[k]['score']:.3f} | {a[k]['clean']:.1%} | {b[k]['clean']:.1%} |" for k, n in names.items()]
seeds = a["RL policy"]["seeds"]
src = f"averaged over {seeds} training runs" if seeds > 1 else "from one training run; two more are in progress"
text = (f"{sets[0]['n']:,} held-out posters ({sets[1]['n']:,} for the larger sizes), {src}. *Clean* means no overlap, photo subject "
        "fully visible and reading order correct.\n\n" + "\n".join(rows))
if seeds > 1:
    text += "\n\nClean rate by training run: " + ", ".join(f"{v:.1%}" for v in a["RL policy"]["clean_by_seed"]) + "."
p = Path("README.md")
s = p.read_text(encoding="utf-8")
p.write_text(re.sub(r"(<!--RESULTS-->\n).*?(<!--/RESULTS-->)", lambda m: m[1] + text + "\n" + m[2], s, flags=re.S), encoding="utf-8")
