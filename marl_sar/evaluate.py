"""Paired evaluation: every method flies exactly the same held-out missions.

    python -m marl_sar.evaluate --runs runs/distill_s0 runs/distill_s1 --out results

Writes one row per mission to results/missions.csv. Training uses seeds around
1000. Hyper-parameters were chosen on TUNE_SEED. Reported numbers use EVAL_SEED,
which was not looked at until every setting was final.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .planners import plan
from .policy import Actor, choose
from .sim import SimConfig, VecSAR

TUNE_SEED = 987_654      # missions looked at while choosing hyper-parameters
EVAL_SEED = 20_270_103   # fresh missions, used only for the reported results
CAP = 900

# name -> SimConfig overrides. 30x30, 4 drones, half open / half rooms unless stated.
CONDITIONS = {
    "radio_full": dict(comm=(999.0,)),
    "radio_8": dict(comm=(8.0,)),
    "radio_4": dict(comm=(4.0,)),
    "radio_none": dict(comm=(0.0,)),
    "failures": dict(comm=(8.0,), fail_prob=0.25),
    "drones_2": dict(comm=(8.0,), num_agents=2),
    "drones_6": dict(comm=(8.0,), num_agents=6),
    "drones_8": dict(comm=(8.0,), num_agents=8),
    "grid_20": dict(comm=(8.0,), size=20),
    "grid_45": dict(comm=(8.0,), size=45),
}


def load_actor(run) -> Actor:
    ck = torch.load(Path(run) / "actor.pt", map_location="cpu")
    net = Actor(ck["variant"], scale=ck.get("scale", "logits"))
    net.load_state_dict(ck["actor"])
    net.margin = ck.get("margin", 0.0)
    return net.eval()


def policy_fn(method, seed=0):
    """``method`` is a planner name or an Actor. Returns env -> actions."""
    rng = np.random.default_rng(seed)
    if isinstance(method, str):
        return lambda env: plan(method, env.feat, rng)

    def act(env):
        E, N = env.E, env.N
        live = np.flatnonzero(env.live)
        out = np.full((E, N), 4, dtype=np.int64)
        x = (getattr(env, k)[live].reshape((-1,) + getattr(env, k).shape[2:])
             for k in ("loc", "coa", "feat", "legal"))
        out[live] = choose(method, *x, rng).reshape(len(live), N)
        return out
    return act


def fly(method, overrides: dict, missions: int, seed: int = EVAL_SEED, cap: int = CAP) -> dict:
    cfg = SimConfig(**{"max_steps": cap, **overrides})
    env = VecSAR(cfg, missions, seed=seed, autoreset=False)
    act = policy_fn(method)
    steps = np.full(missions, cap)
    half = np.full(missions, cap)
    cov90 = np.full(missions, cap)
    while env.live.any():
        live = env.live.astype(bool).copy()
        env.step(act(env))
        half = np.where(live & (half == cap) & (env.found * 2 >= cfg.num_targets), env.t, half)
        cov90 = np.where(live & (cov90 == cap) & (env.coverage() >= 0.9), env.t, cov90)
        steps = np.where(live & (env.found >= cfg.num_targets), env.t, steps)
    return {"steps": steps, "success": (env.found >= cfg.num_targets).astype(int), "found": env.found,
            "half": half, "coverage": env.coverage(), "bumps": env.bumps}


def boot_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--planners", nargs="*", default=["random_legal", "greedy", "voronoi", "sector", "hybrid"])
    p.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    p.add_argument("--missions", type=int, default=400)
    p.add_argument("--tune", action="store_true", help="use the tuning missions instead")
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    methods = [(n, "-", n) for n in a.planners]
    for r in a.runs:
        name, _, seed = Path(r).name.rpartition("_s")
        methods.append((name, seed, load_actor(r)))
        if methods[-1][2].margin > 0:                    # ablation: same network, no safety margin
            bare = load_actor(r)
            bare.margin = 0.0
            methods.append((name + "_nomargin", seed, bare))
    path = Path(a.out) / "missions.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "method", "seed", "mission", "steps", "success", "found", "half",
                    "coverage", "bumps"])
        for cond in a.conditions:
            for name, seed, m in methods:
                # these nearly always run to the time limit, so fewer missions suffice
                n = min(a.missions, 100) if name in ("random_legal", "mappo_local") else a.missions
                r = fly(m, CONDITIONS[cond], n, TUNE_SEED if a.tune else EVAL_SEED)
                for k in range(n):
                    w.writerow([cond, name, seed, k, r["steps"][k], r["success"][k], r["found"][k],
                                r["half"][k], f"{r['coverage'][k]:.4f}", r["bumps"][k]])
                fh.flush()
                lo, hi = boot_ci(r["steps"].astype(float))
                print(f"{cond:11s} {name:13s} {seed:>2s}  steps {r['steps'].mean():6.1f} "
                      f"[{lo:5.1f}, {hi:5.1f}]  success {r['success'].mean():.3f}", flush=True)
    print("wrote", path)


if __name__ == "__main__":
    main()
