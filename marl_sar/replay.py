"""Record real missions, step by step, for the 3D viewer and the README animation."""
from __future__ import annotations

import numpy as np

from .evaluate import CAP, EVAL_SEED, policy_fn
from .sim import SimConfig, VecSAR


def record(method, overrides: dict, mission: int, seed: int = EVAL_SEED,
           missions: int = 100) -> dict:
    """Fly the first ``missions`` evaluation missions and keep everything needed to redraw one.

    They are flown together because planners break ties with one random stream for the whole batch:
    this way the recorded flight is exactly the one ``evaluate.fly`` measures with the same count.
    """
    cfg = SimConfig(**{"max_steps": CAP, **overrides})
    env = VecSAR(cfg, missions, seed=seed, autoreset=False)
    e, act = mission, policy_fn(method)
    size = cfg.size
    seen_at = np.where(env.team[e] == 1, 0, -1)
    found_at = {}
    start_targets = {tuple(map(int, p)) for p in np.argwhere(env.tgt[e])}
    all_targets = set(start_targets)
    path, alive = [env.pos[e].tolist()], [env.alive[e].tolist()]
    while env.live[e]:
        env.step(act(env))
        t = int(env.t[e])
        seen_at[(env.team[e] == 1) & (seen_at < 0)] = t
        left = {tuple(map(int, p)) for p in np.argwhere(env.tgt[e])}
        for p in start_targets - left:
            found_at[p] = t
        start_targets = left
        path.append(env.pos[e].tolist())
        alive.append(env.alive[e].tolist())
    return {"size": size, "steps": int(env.t[e]), "comm": float(env.comm[e]),
            "wall": env.wall[e].reshape(-1).tolist(), "seen": seen_at.reshape(-1).tolist(),
            "targets": [[*p, found_at.get(p, -1)] for p in sorted(all_targets)],
            "path": path, "alive": alive}
