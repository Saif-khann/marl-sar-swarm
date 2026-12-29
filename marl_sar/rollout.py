"""Counterfactual rollouts: what does ONE different move cost the whole team?

For drone i in a given mission state and each legal move a, copy the mission, let drone i
play a while its teammates do what they would have done anyway, then let everybody follow
the base planner until the map is scanned. The result is the expected remaining mission
time after a. All moves are tried in the same mission, so map, radio and failures cancel
out and only the effect of the move is left.

This is one step of policy improvement by rollout (Bertsekas, "Multiagent rollout
algorithms and reinforcement learning", arXiv:1910.00120). The rollouts see the true
state, so they are used only as a TEACHER. ``distill.py`` regresses them onto what a drone
can actually observe, which averages over everything the drone cannot know.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .sim import DC, DR, INF, NUM_ACTIONS, _bfs, _look, _radio


@njit(cache=True)
def _sector_move(e, i, scan, wallk, pos, head, epoch, sector, src, dist, q):
    """The assigned-sector planner of planners.py, for one drone, without building features."""
    H, W = scan.shape[2], scan.shape[3]
    r0, c0 = pos[e, i, 0], pos[e, i, 1]
    for attempt in range(3):          # own sector, whole map, whole map after a new sweep
        n = 0
        for r in range(H):
            for c in range(W):
                ok = scan[e, i, r, c] == 0 and wallk[e, i, r, c] == 0
                if attempt == 0 and sector[r, c] != i:
                    ok = False
                src[r, c] = ok
                n += ok
        if n:
            _bfs(wallk[e, i], src, r0, c0, dist, q)
            if dist[r0, c0] < INF:
                best, best_score = 4, -1e9
                for a in range(NUM_ACTIONS):
                    rr, cc = r0 + DR[a], c0 + DC[a]
                    if not (0 <= rr < H and 0 <= cc < W) or wallk[e, i, rr, cc]:
                        continue
                    gain = 0
                    for r in range(max(0, rr - 1), min(H, rr + 2)):
                        for c in range(max(0, cc - 1), min(W, cc + 2)):
                            gain += scan[e, i, r, c] == 0
                    score = -1000.0 * dist[rr, cc] + 10.0 * gain + (a == head[e, i] and a < 4)
                    if score > best_score:
                        best, best_score = a, score
                return best
        if attempt == 1:
            epoch[e, i] += 1
            scan[e, i] = 0
            for r in range(max(0, r0 - 1), min(H, r0 + 2)):
                for c in range(max(0, c0 - 1), min(W, c0 + 2)):
                    scan[e, i, r, c] = 1
    return 4


@njit(cache=True)
def _finish(first, t, S, wall, sector, scan, wallk, team, tgt, found, pos, head, alive, fail_t,
            heard, heard_t, epoch, comm, free, M, horizon, src, dist, q):
    """Play ``first`` then the planner. All arrays have a leading dimension of 1 and are overwritten."""
    H, W, N = wall.shape[1], wall.shape[2], pos.shape[1]
    covered = 0
    for r in range(H):
        for c in range(W):
            covered += team[0, r, c] and not wall[0, r, c]
    act = np.empty(N, dtype=np.int64)
    cost = 0.0
    for k in range(horizon):
        t += 1
        up = 0
        for i in range(N):
            if alive[0, i] and t >= fail_t[0, i]:
                alive[0, i] = 0
            up += alive[0, i]
        if up == 0:
            return cost + (horizon - k) * (1.0 - (covered / free) ** M)
        for i in range(N):
            if alive[0, i]:
                act[i] = first[i] if k == 0 else _sector_move(0, i, scan, wallk, pos, head, epoch,
                                                              sector, src, dist, q)
        for i in range(N):
            if alive[0, i]:
                r, c = pos[0, i, 0] + DR[act[i]], pos[0, i, 1] + DC[act[i]]
                if 0 <= r < H and 0 <= c < W and wall[0, r, c] == 0:
                    pos[0, i, 0], pos[0, i, 1] = r, c
                    head[0, i] = act[i]
        for i in range(N):
            if alive[0, i]:
                new, _ = _look(0, i, S, scan, wallk, team, wall, tgt, found, pos, 1.0)
                covered += new
        if comm > 0:
            _radio(0, scan, wallk, epoch, pos, alive, heard, heard_t, t, comm)
        cost += 1.0 - (covered / free) ** M
        if covered >= 0.99 * free:
            break
    return cost


@njit(parallel=True, cache=True)
def action_costs(envs, drones, joint, legal, out, t, wall, sector, scan, wallk, team, pos, head,
                 alive, fail_t, heard, heard_t, epoch, comm, free, M, horizon):
    """out[k, a] = expected remaining time if drone drones[k] of mission envs[k] plays a now."""
    H, W, N = wall.shape[1], wall.shape[2], pos.shape[1]
    for k in prange(len(envs)):
        e, i = envs[k], drones[k]
        S = np.zeros(1, dtype=np.uint64)
        src = np.empty((H, W), dtype=np.uint8)
        dist = np.empty((H, W), dtype=np.int64)
        q = np.empty(H * W, dtype=np.int64)
        tgt = np.zeros((1, H, W), dtype=np.uint8)
        found = np.zeros(1, dtype=np.int64)
        first = joint[e].copy()
        for a in range(NUM_ACTIONS):
            if not legal[e, i, a]:
                out[k, a] = np.nan
                continue
            first[i] = a
            out[k, a] = _finish(first, t[e], S, wall[e:e + 1], sector, scan[e:e + 1].copy(),
                                wallk[e:e + 1].copy(), team[e:e + 1].copy(), tgt, found,
                                pos[e:e + 1].copy(), head[e:e + 1].copy(), alive[e:e + 1].copy(),
                                fail_t[e:e + 1], heard[e:e + 1].copy(), heard_t[e:e + 1].copy(),
                                epoch[e:e + 1].copy(), comm[e], free[e], M, horizon, src, dist, q)


def costs(env, envs, drones, joint, horizon=250) -> np.ndarray:
    out = np.empty((len(envs), NUM_ACTIONS))
    action_costs(np.asarray(envs, dtype=np.int64), np.asarray(drones, dtype=np.int64),
                 joint.astype(np.int64), env.legal, out, env.t, env.wall, env.sector, env.scan,
                 env.wallk, env.team, env.pos, env.head, env.alive, env.fail_t, env.heard,
                 env.heard_t, env.epoch, env.comm, env.free, env.cfg.num_targets, horizon)
    return out
