"""Learn from counterfactual rollouts (the main method of this repository).

    python -m marl_sar.distill --seed 0 --out runs/distill_s0

Round 0 flies the assigned-sector planner, later rounds fly the current student, so the
student is trained on the situations it gets itself into (DAgger, Ross et al. 2011,
arXiv:1011.0686). In a random subset of decisions the teacher measures how much expected
mission time every legal move would cost (rollout.py), and the student regresses those
differences from the drone's own belief. At execution each drone takes the move with the
largest predicted saving, if that saving is clear enough (policy.choose): no search, no
central computer, no hidden information.

The 8 rotations and reflections of the egocentric views give 8 equally valid training
examples for each label.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .planners import plan
from .policy import VARIANTS, Actor, choose
from .rollout import costs
from .sim import NUM_ACTIONS, PER_ACTION, SimConfig, VecSAR

A = NUM_ACTIONS


def _symmetries():
    """(flip rows, flip columns, transpose) with the matching reordering of the 5 actions."""
    out = []
    for fr in (0, 1):
        for fc in (0, 1):
            for tr in (0, 1):
                perm = []                       # perm[new action] = old action
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)):
                    r, c = (dc, dr) if tr else (dr, dc)
                    r, c = (-r if fr else r), (-c if fc else c)
                    perm.append({(-1, 0): 0, (1, 0): 1, (0, -1): 2, (0, 1): 3, (0, 0): 4}[(r, c)])
                out.append((fr, fc, tr, torch.tensor(perm)))
    return out


SYM = _symmetries()


def transform(loc, coa, feat, legal, y, k):
    fr, fc, tr, perm = SYM[k]
    dims = [d for d, on in ((-2, fr), (-1, fc)) if on]
    if dims:
        loc, coa = loc.flip(dims), coa.flip(dims)
    if tr:
        loc, coa = loc.transpose(-1, -2), coa.transpose(-1, -2)
    per = feat[:, :PER_ACTION * A].reshape(-1, PER_ACTION, A)[:, :, perm].reshape(-1, PER_ACTION * A)
    return loc, coa, torch.cat([per, feat[:, PER_ACTION * A:]], 1), legal[:, perm], y[:, perm]


def collect(env, n, actor, rng, eps):
    """Fly and label until ``n`` decisions have been labelled."""
    store = [[] for _ in range(6)]
    got = 0
    while got < n:
        if actor is None:
            joint = plan("sector", env.feat, rng)
        else:
            x = (getattr(env, k).reshape((-1,) + getattr(env, k).shape[2:]) for k in ("loc", "coa", "feat", "legal"))
            joint = choose(actor, *x, rng).reshape(env.E, env.N)
        # label about one drone in each third mission, so that labels are weakly correlated
        up = env.alive.astype(bool) & (rng.random((env.E, env.N)) < 1 / (3 * env.N))
        envs, drones = np.nonzero(up)
        if len(envs):
            c = costs(env, envs, drones, joint)
            for s, v in zip(store, (env.loc, env.coa, env.feat)):
                s.append(v[envs, drones].astype(np.float16))
            store[3].append(env.legal[envs, drones].copy())
            store[4].append(c.astype(np.float32))
            store[5].append(envs.copy())
            got += len(envs)
        wild = plan("random_legal", env.feat, rng)
        env.step(np.where(rng.random(joint.shape) < eps, wild, joint))
    return [torch.from_numpy(np.concatenate(s)) for s in store]


def targets(cost, legal, clip=5.0):
    """Saving of each move against the average legal move, in steps of expected mission time."""
    c = torch.nan_to_num(cost)
    mean = (c * legal).sum(1, keepdim=True) / legal.sum(1, keepdim=True)
    return ((mean - c) * legal).clamp(-clip, clip)


def fit(actor, data, epochs, lr, batch, gen, wd=1e-4):
    loc, coa, feat, legal, cost = data
    y = targets(cost, legal)
    opt = torch.optim.AdamW([p for p in actor.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    n = len(y)
    total, step, losses = epochs * (n // batch), 0, []
    for _ in range(epochs):
        order = torch.randperm(n, generator=gen)
        for idx in order.split(batch):
            if len(idx) < batch:
                continue
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, 2.0 * (1 - step / total) + 0.02)
            k = int(torch.randint(8, (1,), generator=gen))
            a, b, f, m, t = transform(loc[idx].float(), coa[idx].float(), feat[idx].float(), legal[idx], y[idx], k)
            loss = regression_loss(actor(a, b, f, m), m, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            opt.step()
            step += 1
            losses.append(loss.item())
    return float(np.mean(losses[-max(1, n // batch):]))


def regression_loss(pred, legal, target):
    p = torch.where(legal, pred, torch.zeros_like(pred))
    p = p - (p * legal).sum(1, keepdim=True) / legal.sum(1, keepdim=True)
    e = torch.nn.functional.smooth_l1_loss(p, target, reduction="none", beta=0.5) * legal
    return e.sum() / legal.sum()


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS, default="residual")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--labels", type=int, default=160_000)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--epochs", type=int, default=12, help="passes over all data so far, each round")
    p.add_argument("--last-epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eps", type=float, default=0.03, help="random moves mixed into data collection")
    p.add_argument("--margin", type=float, default=0.15, help="safety margin while collecting data")
    p.add_argument("--fly-margin", type=float, default=0.10, help="safety margin of the saved policy "
                   "(chosen on the tuning missions), see policy.choose")
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--size", type=int, default=30)
    p.add_argument("--comm", type=float, nargs="+", default=[0, 4, 8, 999])
    p.add_argument("--fail", type=float, default=0.15)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def train(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    torch.manual_seed(a.seed)
    gen, rng = torch.Generator().manual_seed(a.seed), np.random.default_rng(a.seed)
    cfg = SimConfig(size=a.size, num_agents=a.agents, comm=tuple(a.comm), fail_prob=a.fail,
                    max_steps=400, expected=True)
    env = VecSAR(cfg, a.envs, seed=5000 + a.seed)
    for _ in range(80):                                   # spread the missions out in time
        env.step(plan("sector", env.feat, rng))
    held = None
    data, actor, t0 = None, None, time.time()
    with open(out / "train_log.csv", "w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["round", "labels", "seconds", "train_loss", "held_out_loss", "regret_student",
                      "regret_planner"])
        for r in range(a.rounds):
            new = collect(env, a.labels // a.rounds, actor, rng, a.eps)
            out_of_training = new.pop() % 20 == 0          # 5% of the missions are never trained on
            test, new = [x[out_of_training] for x in new], [x[~out_of_training] for x in new]
            held = test if held is None else [torch.cat(p) for p in zip(held, test)]
            data = new if data is None else [torch.cat(p) for p in zip(data, new)]
            t1 = time.time()
            actor = Actor(a.variant, scale="steps")
            actor.margin = a.margin
            loss = fit(actor, data, a.last_epochs if r == a.rounds - 1 else a.epochs, a.lr, a.batch, gen)
            actor.eval()
            with torch.no_grad():
                loc, coa, feat, legal, cost = held
                pred = actor(loc.float(), coa.float(), feat.float(), legal)
                hl = regression_loss(pred, legal, targets(cost, legal)).item()
                best = torch.where(legal, cost, torch.inf).min(1).values
                pick = cost.gather(1, pred.argmax(1, keepdim=True)).squeeze(1)
                pl = torch.from_numpy(plan("sector", feat.float().numpy(), rng))
                ref = cost.gather(1, pl[:, None]).squeeze(1)
            row = [r, len(data[0]), round(time.time() - t0, 1), round(loss, 4), round(hl, 4),
                   round((pick - best).mean().item(), 4), round((ref - best).mean().item(), 4)]
            log.writerow(row)
            fh.flush()
            torch.save({"variant": a.variant, "scale": "steps", "margin": a.fly_margin, "actor": actor.state_dict(), "labels": len(data[0])},
                       out / "actor.pt")
            print(f"round {r}: {row[1]} labels, {row[2]:.0f}s (fit {time.time() - t1:.0f}s), loss {loss:.4f} "
                  f"held-out {hl:.4f}, regret per move: student {row[5]:.3f}, planner {row[6]:.3f}", flush=True)


if __name__ == "__main__":
    train(parse())
