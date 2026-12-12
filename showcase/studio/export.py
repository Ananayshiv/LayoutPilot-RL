"""Export a trained policy for the browser, plus reference outputs for the parity test.

    python -m studio.export --run runs/main_s0
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch

from .env import HORIZON, sample_briefs, score, step
from .evaluate import load


def as_json(s, b):
    els = [dict(zip("xywh", map(float, s.rect[b, i])), role=int(s.role[b, i])) for i in range(int(s.mask[b].sum()))]
    subj = [dict(zip("xywh", map(float, s.subj[b, i]))) for i in range(int(s.smask[b].sum()))]
    return dict(els=els, subj=subj)


def pack(run, critic):
    model = load(Path(run) / "policy.pt", "cpu")
    tensors, chunks, off = [], [], 0
    for k, v in model.state_dict().items():
        if k.startswith("value") and not critic:
            continue
        tensors.append([k, off, list(v.shape)])
        chunks.append(v.numpy().astype("<f4").ravel())
        off += v.numel()
    raw = np.concatenate(chunks).tobytes()
    return model, dict(meta=dict(cfg=model.cfg, tensors=tensors, run=run), b64=base64.b64encode(raw).decode())


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/main_s0")
    p.add_argument("--myopic", default="runs/myopic_s0")        # gamma = 0, raced against the main policy
    a = p.parse_args()
    model, packed = pack(a.run, critic=True)
    packed["myopic"] = pack(a.myopic, critic=False)[1]
    Path("demo/weights.json").write_text(json.dumps(packed))

    s = sample_briefs(200, torch.Generator().manual_seed(90_000), 3, 8)
    cases = [dict(state=as_json(s, b), score=float(score(s)[b])) for b in range(200)]
    logits, value = model(s, 0)
    for b, c in enumerate(cases):
        c["logits"] = [float(x) for x in logits[b]]
        c["value"] = float(value[b])
    for t in range(HORIZON):
        s = step(s, model(s, t)[0].argmax(-1))
    final = score(s)
    for b, c in enumerate(cases):
        c["final"] = float(final[b])
    Path("tests/parity.json").write_text(json.dumps(cases))
    print("exported", a.run, "and", a.myopic)


if __name__ == "__main__":
    main()
