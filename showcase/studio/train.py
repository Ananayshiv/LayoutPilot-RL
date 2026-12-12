"""PPO-Clip from scratch on the batched layout environment.

    python -m studio.train --seed 0 --updates 600 --out runs/main_s0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from .env import HORIZON, sample_briefs, score, step, to
from .model import Policy, features
from .env import legal
from .fullspeed import full_speed

VAL_SEED, TRAIN_SEED = 50_000, 1_000_000     # test briefs use 90_000+ (see evaluate.py)


def gae(rew, val, gamma, lam):
    """rew, val: [T, B] for complete episodes, so the value after the last step is 0."""
    adv, run = torch.zeros_like(rew), torch.zeros_like(rew[0])
    for t in reversed(range(len(rew))):
        nxt = val[t + 1] if t + 1 < len(rew) else 0.0
        run = rew[t] + gamma * nxt - val[t] + gamma * lam * run
        adv[t] = run
    return adv


@torch.no_grad()
def rollout(model, s, sample=True):
    keep = {k: [] for k in ("tok", "pair", "ok", "act", "logp", "val", "rew")}
    old = score(s)
    for t in range(HORIZON):
        tok, pair, mask = features(s, t)
        ok = legal(s)
        logits, val = model.run(tok, pair, mask, ok)
        logp = logits.log_softmax(-1)
        act = torch.multinomial(logp.exp(), 1).squeeze(1) if sample else logits.argmax(-1)
        s = step(s, act)
        new = score(s)
        for k, v in zip(keep, (tok, pair, ok, act, logp.gather(1, act[:, None]).squeeze(1), val, (new - old) * 10)):
            keep[k].append(v)
        old = new
    return {k: torch.stack(v) for k, v in keep.items()}, mask, s


@torch.no_grad()
def play(model, s):
    for t in range(HORIZON):
        s = step(s, model(s, t)[0].argmax(-1))
    return s


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--updates", type=int, default=600)
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--no-pair-bias", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    full_speed()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(TRAIN_SEED + a.seed)
    val_set = to(sample_briefs(512, torch.Generator().manual_seed(VAL_SEED)), dev)
    model = Policy(pair_bias=not a.no_pair_bias).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
    best, log, first, spent = -1e9, [], 1, 0.0
    ckpt = out / "resume.pt"                    # lets an interrupted run continue exactly where it was
    if ckpt.exists():
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        best, log, first, spent = c["best"], c["log"], c["update"] + 1, c["spent"]
        gen.set_state(c["gen"])
        torch.set_rng_state(c["rng"])
        if dev == "cuda":
            torch.cuda.set_rng_state(c["cuda"])
        print("resumed at update", first, flush=True)
    start = time.time() - spent
    for u in range(first, a.updates + 1):
        frac = 1 - (u - 1) / a.updates
        opt.param_groups[0]["lr"] = a.lr * max(frac, 0.05)
        ent_coef = a.entropy * frac
        s0 = to(sample_briefs(a.envs, gen), dev)
        d, mask, end = rollout(model, s0)
        adv = gae(d["rew"], d["val"], a.gamma, a.lam)
        ret = adv + d["val"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = {k: v.flatten(0, 1) for k, v in d.items()}
        flat |= dict(adv=adv.flatten(), ret=ret.flatten(), mask=mask.repeat(HORIZON, 1))
        kl = 0.0
        for _ in range(a.epochs):
            kls = []
            for i in torch.randperm(len(flat["act"]), device=dev).split(a.minibatch):
                with torch.autocast(dev, torch.bfloat16):
                    logits, v = model.run(flat["tok"][i], flat["pair"][i], flat["mask"][i], flat["ok"][i])
                v, lp = v.float(), logits.float().log_softmax(-1)
                lr_ = lp.gather(1, flat["act"][i][:, None]).squeeze(1) - flat["logp"][i]
                ratio, A = lr_.exp(), flat["adv"][i]
                pg = -torch.minimum(ratio * A, ratio.clamp(1 - a.clip, 1 + a.clip) * A).mean()
                ent = -(lp.exp() * lp.clamp(min=-30)).sum(-1).mean()
                loss = pg + 0.5 * (v - flat["ret"][i]).square().mean() - ent_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                kls.append(((ratio - 1) - lr_).mean().detach())
            kl = torch.stack(kls).mean().item()
            if kl > 1.5 * a.target_kl:
                break
        if u % 20 == 0 or u in (1, a.updates):
            q = score(play(model, val_set)).mean().item()
            log.append(dict(update=u, steps=u * a.envs * HORIZON, train=score(end).mean().item(), val=q,
                            entropy=ent.item(), kl=kl, seconds=round(time.time() - start)))
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in log[-1].items()}), flush=True)
            if q > best:            # checkpoint chosen on validation briefs, never on test briefs
                best = q
                torch.save(dict(model=model.state_dict(), cfg=model.cfg, update=u, val=q, args=vars(a)), out / "policy.pt")
            tmp = out / "resume.tmp"
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), best=best, log=log, update=u,
                            spent=time.time() - start, gen=gen.get_state(), rng=torch.get_rng_state(),
                            cuda=torch.cuda.get_rng_state() if dev == "cuda" else None), tmp)
            tmp.replace(ckpt)
    (out / "log.json").write_text(json.dumps(log, indent=1))
    ckpt.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
