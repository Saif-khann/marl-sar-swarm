"""The comparison method. MAPPO: PPO with shared decentralised actors and a centralised critic.

    python -m marl_sar.train --variant residual --seed 0 --out runs/mappo_s0

``--steps`` counts drone decisions (missions x drones x time). Every update
appends one line to train_log.csv, and progress.pt is refreshed regularly, so
an interrupted run can be resumed with ``--resume``.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .policy import VARIANTS, Actor, Critic
from .sim import SimConfig, VecSAR


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS, default="residual")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3_000_000)
    p.add_argument("--envs", type=int, default=128)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--size", type=int, default=30)
    p.add_argument("--comm", type=float, nargs="+", default=[0, 4, 8, 999])
    p.add_argument("--fail", type=float, default=0.15)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.997)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.002)
    p.add_argument("--time-cost", type=float, default=0.1)
    p.add_argument("--credit", type=float, default=0.0)
    p.add_argument("--objective", choices=("expected", "sampled"), default="expected")
    p.add_argument("--ema", type=float, default=0.99, help="averaging of actor weights per update")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def train(a) -> None:
    if a.threads:
        torch.set_num_threads(a.threads)
        import numba
        numba.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))
    dev = torch.device(a.device)
    cfg = SimConfig(size=a.size, num_agents=a.agents, comm=tuple(a.comm), fail_prob=a.fail,
                    max_steps=a.max_steps, credit=a.credit, r_time=-a.time_cost,
                    expected=a.objective == "expected")
    env = VecSAR(cfg, a.envs, seed=1000 + a.seed, critic=True)
    actor, critic = Actor(a.variant).to(dev), Critic().to(dev)
    opt = torch.optim.Adam([p for m in (actor, critic) for p in m.parameters() if p.requires_grad],
                           lr=a.lr, eps=1e-5)
    # the policy that gets saved is a running average of the weights, which removes most of the
    # jitter of the last few updates
    mean_actor = {k: v.detach().clone() for k, v in actor.state_dict().items()}
    T, E, N = a.horizon, a.envs, a.agents
    updates, first, seen, wall0 = a.steps // (T * E * N), 0, 0, 0.0
    if a.resume and (out / "progress.pt").exists():
        ck = torch.load(out / "progress.pt", map_location=dev)
        actor.load_state_dict(ck["actor"]); critic.load_state_dict(ck["critic"])
        opt.load_state_dict(ck["opt"])
        mean_actor = ck["mean_actor"]
        first, seen, wall0 = ck["update"], ck["seen"], ck["wall"]
        env = VecSAR(cfg, a.envs, seed=1000 + a.seed + 100_000 * first, critic=True)

    names = ("loc", "coa", "feat", "legal", "cloc", "ccoa", "cfeat")
    buf = {k: torch.zeros((T, E * N) + getattr(env, k).shape[2:],
                          dtype=torch.bool if k == "legal" else torch.float32) for k in names}
    act = torch.zeros(T, E * N, dtype=torch.long)
    logp, val, rew, notdone, alive = (torch.zeros(T, E * N) for _ in range(5))

    def flat(k):
        x = torch.from_numpy(getattr(env, k))
        return x.reshape((E * N,) + x.shape[2:])

    def value():
        return critic(*(flat(k).to(dev) for k in ("cloc", "ccoa", "feat", "cfeat"))).cpu()

    ep_ret, expect, recent = np.zeros(E), np.zeros(E), []
    mode = "a" if first else "w"
    log = open(out / "train_log.csv", mode, newline="")
    writer = csv.writer(log)
    if not first:
        writer.writerow(["steps", "seconds", "expected_steps", "success", "coverage", "return",
                         "entropy", "value_loss", "kl"])
    start = time.time()
    for u in range(first, updates):
        frac = 1.0 - u / updates
        for g in opt.param_groups:
            g["lr"] = a.lr * max(frac, 0.05)
        ent_coef = a.ent * frac
        with torch.no_grad():
            for t in range(T):
                for k in names:
                    buf[k][t].copy_(flat(k))
                alive[t] = torch.from_numpy(env.alive.reshape(-1).astype(np.float32))
                logits = actor(*(flat(k).to(dev) for k in ("loc", "coa", "feat", "legal"))).cpu()
                d = torch.distributions.Categorical(logits=logits)
                act[t] = d.sample()
                logp[t] = d.log_prob(act[t])
                val[t] = value()
                cover = env.coverage()
                r, term, trunc = env.step(act[t].view(E, N).numpy())
                done = term | trunc
                # a time-out ends the episode in the buffer; its value tail is dropped, which
                # is harmless here because time-outs are rare once missions are being solved
                rew[t] = torch.from_numpy(r.reshape(-1))
                notdone[t] = torch.from_numpy(np.repeat(~done, N).astype(np.float32))
                ep_ret += r.mean(1)
                expect += 1.0 - cover ** cfg.num_targets
                for e in np.flatnonzero(done):
                    recent.append((expect[e], float(term[e]), ep_ret[e]))
                    ep_ret[e] = expect[e] = 0.0
            nxt, adv, gae = value(), torch.zeros(T, E * N), torch.zeros(E * N)
            for t in reversed(range(T)):
                delta = rew[t] + a.gamma * nxt * notdone[t] - val[t]
                gae = delta + a.gamma * a.lam * notdone[t] * gae
                adv[t], nxt = gae, val[t]
            ret = adv + val
        idx_all = torch.nonzero(alive.reshape(-1) > 0).squeeze(-1)
        B = {k: v.reshape((T * E * N,) + v.shape[2:]) for k, v in buf.items()}
        f_act, f_logp, f_adv, f_ret = act.reshape(-1), logp.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        stats = np.zeros(3)
        n_mb = 0
        for _ in range(a.epochs):
            order = idx_all[torch.randperm(len(idx_all))]
            for mb in order.split(a.minibatch):
                if len(mb) < a.minibatch // 4:
                    continue
                g = {k: B[k][mb].to(dev) for k in names}
                d = torch.distributions.Categorical(
                    logits=actor(g["loc"], g["coa"], g["feat"], g["legal"]))
                lp = d.log_prob(f_act[mb].to(dev))
                old, ad = f_logp[mb].to(dev), f_adv[mb].to(dev)
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                ratio = (lp - old).exp()
                pg = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad).mean()
                v = critic(g["cloc"], g["ccoa"], g["feat"], g["cfeat"])
                vl = 0.5 * (v - f_ret[mb].to(dev)).pow(2).mean()
                ent = d.entropy().mean()
                loss = pg + 0.5 * vl - ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_([p for gr in opt.param_groups for p in gr["params"]], 0.5)
                opt.step()
                stats += (ent.item(), vl.item(), (old - lp).mean().item())
                n_mb += 1
        for k, v in actor.state_dict().items():
            if v.is_floating_point():
                d_ema = min(a.ema, (u + 1) / (u + 10))
                mean_actor[k].mul_(d_ema).add_(v.detach(), alpha=1 - d_ema)
        seen += T * E * N
        recent = recent[-200:]
        m = np.array(recent).mean(0) if recent else np.full(3, np.nan)
        cov = float(env.coverage().mean())
        secs = wall0 + time.time() - start
        writer.writerow([seen, f"{secs:.1f}", f"{m[0]:.2f}", f"{m[1]:.3f}", f"{cov:.3f}",
                         f"{m[2]:.3f}", *(f"{x:.4f}" for x in stats / max(1, n_mb))])
        log.flush()
        if (u + 1) % 25 == 0 or u + 1 == updates:
            torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(),
                        "opt": opt.state_dict(), "mean_actor": mean_actor, "update": u + 1, "seen": seen, "wall": secs},
                       out / "progress.pt")
            torch.save({"variant": a.variant, "actor": mean_actor, "steps": seen},
                       out / "actor.pt")
            print(f"{seen / 1e6:6.2f}M  {secs:6.0f}s  mission {m[0]:6.1f}  success {m[1]:.3f}  "
                  f"entropy {stats[0] / max(1, n_mb):.3f}", flush=True)
    log.close()


if __name__ == "__main__":
    train(parse())
