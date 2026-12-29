"""Fast vectorised 2D search-and-rescue simulator (NumPy arrays, Numba kernels).

One :class:`VecSAR` steps many independent missions at once. Each mission is a
Dec-POMDP:

* H x W grid with obstacles, a corner launch base, ``num_targets`` hidden targets.
* Every drone sees the 3x3 block around itself. A target in view is detected
  with probability ``1 - p_mis`` per look. Moves: up, down, left, right, stay.
  Drones fly at separate altitudes, so they may share a cell.
* Every drone keeps its OWN belief: which cells it knows to be scanned, which
  walls it knows, and where and when it last heard each teammate.
* Beliefs are merged only between drones that are connected by radio
  (Euclidean ``comm_range``, multi-hop). 0 = no radio, 999 = always connected.
* Optionally each drone fails permanently at a random time with
  probability ``fail_prob``. Nobody is told; the drone just goes silent.

The mission ends when the TEAM has found every target.

Nothing here leaks ground truth to the policy: ``observe`` reads only the
drone's own belief. The one exception is ``critic_*``, the centralised view
that is used for the value function during training and never at execution.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

DR = np.array([-1, 1, 0, 0, 0], dtype=np.int64)
DC = np.array([0, 0, -1, 1, 0], dtype=np.int64)
NUM_ACTIONS = 5
INF = 9999
CROP = 11            # both map views are CROP x CROP, centred on the drone
POOL = 5             # cells per coarse pixel: the coarse view spans 55 x 55 cells
LOCAL_CH, COARSE_CH = 3, 4
PER_ACTION = 6       # legal, d_near, d_voronoi, d_sector, gain, same heading
N_GLOBAL = 9
N_FEAT = PER_ACTION * NUM_ACTIONS + N_GLOBAL
STALE = 30           # a teammate unheard for this many steps is ignored


# --------------------------------------------------------------------- random
@njit(cache=True)
def _u64(s, e):
    """splitmix64: one independent, reproducible stream per mission."""
    s[e] += np.uint64(0x9E3779B97F4A7C15)
    z = s[e]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def _rand(s, e):
    return float(_u64(s, e) >> np.uint64(11)) / 9007199254740992.0


@njit(cache=True)
def _randint(s, e, n):
    return min(int(_rand(s, e) * n), n - 1)


# ----------------------------------------------------------------------- maps
@njit(cache=True)
def _make_map(s, e, wall, kind, density):
    H, W = wall.shape
    wall[:] = 0
    if kind == 1:  # rooms: a damaged building, wall lines pierced by doors
        step = 6 + _randint(s, e, 4)
        for line in range(step, H - 1, step):
            wall[line, :] = 1
        for line in range(step, W - 1, step):
            wall[:, line] = 1
        for line in range(step, H - 1, step):
            for c0 in range(0, W, step):
                c = c0 + 1 + _randint(s, e, step - 2)
                for k in range(2):
                    if c + k < W:
                        wall[line, c + k] = 0
        for line in range(step, W - 1, step):
            for r0 in range(0, H, step):
                r = r0 + 1 + _randint(s, e, step - 2)
                for k in range(2):
                    if r + k < H:
                        wall[r + k, line] = 0
        density = density * 0.4
    for r in range(H):
        for c in range(W):
            if _rand(s, e) < density:
                wall[r, c] = 1
    wall[:3, :3] = 0
    # fill every pocket that cannot be reached from the base
    reach = np.zeros((H, W), dtype=np.uint8)
    q = np.empty(H * W, dtype=np.int64)
    q[0] = 0
    reach[0, 0] = 1
    head, tail = 0, 1
    while head < tail:
        r, c = q[head] // W, q[head] % W
        head += 1
        for a in range(4):
            rr, cc = r + DR[a], c + DC[a]
            if 0 <= rr < H and 0 <= cc < W and wall[rr, cc] == 0 and reach[rr, cc] == 0:
                reach[rr, cc] = 1
                q[tail] = rr * W + cc
                tail += 1
    for r in range(H):
        for c in range(W):
            if reach[r, c] == 0:
                wall[r, c] = 1
    return tail


@njit(cache=True)
def _make_sectors(sector, N):
    """Equal-area angular wedges around the launch corner, one per drone."""
    H, W = sector.shape
    ang = np.empty(H * W)
    for r in range(H):
        for c in range(W):
            ang[r * W + c] = np.arctan2(r + 0.5, c + 0.5)
    order = np.argsort(ang)
    for k in range(H * W):
        sector[order[k] // W, order[k] % W] = k * N // (H * W)


# -------------------------------------------------------------------- mission
@njit(cache=True)
def _look(e, i, S, scan, wallk, team, wall, tgt, found, pos, p_mis):
    """Scan the 3x3 block around drone i. Returns (new team cells, detections)."""
    H, W = wall.shape[1], wall.shape[2]
    new, hits = 0, 0
    for r in range(max(0, pos[e, i, 0] - 1), min(H, pos[e, i, 0] + 2)):
        for c in range(max(0, pos[e, i, 1] - 1), min(W, pos[e, i, 1] + 2)):
            scan[e, i, r, c] = 1
            if wall[e, r, c]:
                wallk[e, i, r, c] = 1
            elif team[e, r, c] == 0:
                new += 1
            team[e, r, c] = 1
            if tgt[e, r, c] and _rand(S, e) >= p_mis:
                tgt[e, r, c] = 0
                found[e] += 1
                hits += 1
    return new, hits


@njit(cache=True)
def _radio(e, scan, wallk, epoch, pos, alive, heard, heard_t, t, rng_e):
    """Merge beliefs inside every connected radio component."""
    N = pos.shape[1]
    H, W = scan.shape[2], scan.shape[3]
    comp = np.full(N, -1, dtype=np.int64)
    stack = np.empty(N, dtype=np.int64)
    r2 = float(rng_e) * float(rng_e)
    for i in range(N):
        if alive[e, i]:
            heard[e, i, i, 0], heard[e, i, i, 1], heard_t[e, i, i] = pos[e, i, 0], pos[e, i, 1], t
    for root in range(N):
        if comp[root] >= 0 or not alive[e, root]:
            continue
        comp[root] = root
        stack[0] = root
        top, size = 1, 1
        while top:
            top -= 1
            a = stack[top]
            for b in range(N):
                if comp[b] < 0 and alive[e, b]:
                    d2 = (pos[e, a, 0] - pos[e, b, 0]) ** 2 + (pos[e, a, 1] - pos[e, b, 1]) ** 2
                    if rng_e > 0 and d2 <= r2:
                        comp[b] = root
                        stack[top] = b
                        top += 1
                        size += 1
        if size == 1:
            continue
        E = 0
        for i in range(N):
            if comp[i] == root and epoch[e, i] > E:
                E = epoch[e, i]
        for r in range(H):
            for c in range(W):
                s, w = 0, 0
                for i in range(N):
                    if comp[i] == root:
                        w |= wallk[e, i, r, c]
                        if epoch[e, i] == E:
                            s |= scan[e, i, r, c]
                for i in range(N):
                    if comp[i] == root:
                        scan[e, i, r, c] = s
                        wallk[e, i, r, c] = w
        for j in range(N):
            best = -1
            for i in range(N):
                if comp[i] == root and (best < 0 or heard_t[e, i, j] > heard_t[e, best, j]):
                    best = i
            for i in range(N):
                if comp[i] == root:
                    heard[e, i, j, 0] = heard[e, best, j, 0]
                    heard[e, i, j, 1] = heard[e, best, j, 1]
                    heard_t[e, i, j] = heard_t[e, best, j]
        for i in range(N):
            if comp[i] == root:
                epoch[e, i] = E


@njit(cache=True)
def _reset_one(e, S, wall, sector, scan, wallk, team, tgt, found, pos, head, alive, fail_t,
               heard, heard_t, epoch, t, free, comm, comm_choices, kind_p, density, M, p_mis,
               fail_prob):
    N, H, W = pos.shape[1], wall.shape[1], wall.shape[2]
    kind = 1 if _rand(S, e) < kind_p else 0
    n_free = _make_map(S, e, wall[e], kind, density)
    while n_free < 0.4 * H * W:   # reject the rare map that is mostly sealed off
        n_free = _make_map(S, e, wall[e], kind, density)
    free[e] = n_free
    scan[e] = 0; wallk[e] = 0; team[e] = 0; tgt[e] = 0
    found[e] = 0; t[e] = 0
    placed = 0
    while placed < M:
        r, c = _randint(S, e, H), _randint(S, e, W)
        if wall[e, r, c] == 0 and tgt[e, r, c] == 0 and not (r < 4 and c < 4):
            tgt[e, r, c] = 1
            placed += 1
    comm[e] = comm_choices[_randint(S, e, len(comm_choices))]
    for i in range(N):
        pos[e, i, 0], pos[e, i, 1] = (i % 9) // 3, (i % 9) % 3
        head[e, i] = 4
        alive[e, i] = 1
        epoch[e, i] = 0
        u, when = _rand(S, e), _randint(S, e, 100)
        fail_t[e, i] = 20 + when if u < fail_prob else INF
        for j in range(N):   # everyone knows the launch positions
            heard[e, i, j, 0], heard[e, i, j, 1] = (j % 9) // 3, (j % 9) % 3
            heard_t[e, i, j] = 0
    for i in range(N):
        _look(e, i, S, scan, wallk, team, wall, tgt, found, pos, p_mis)
    _radio(e, scan, wallk, epoch, pos, alive, heard, heard_t, 0, comm[e])


@njit(parallel=True, cache=True)
def _reset_many(mask, S, wall, sector, scan, wallk, team, tgt, found, pos, head, alive, fail_t,
                heard, heard_t, epoch, t, free, comm, comm_choices, kind_p, density, M, p_mis,
                fail_prob):
    for e in prange(wall.shape[0]):
        if mask[e]:
            _reset_one(e, S, wall, sector, scan, wallk, team, tgt, found, pos, head, alive, fail_t,
                       heard, heard_t, epoch, t, free, comm, comm_choices, kind_p, density, M,
                       p_mis, fail_prob)


@njit(parallel=True, cache=True)
def _step_many(act, live, S, wall, scan, wallk, team, tgt, found, pos, head, alive, fail_t,
               heard, heard_t, epoch, t, comm, p_mis, new_cells, own_cells, hits, bumps):
    H, W, N = wall.shape[1], wall.shape[2], pos.shape[1]
    for e in prange(wall.shape[0]):
        new_cells[e], hits[e] = 0, 0
        own_cells[e] = 0
        if not live[e]:
            continue
        t[e] += 1
        for i in range(N):
            if alive[e, i] and t[e] >= fail_t[e, i]:
                alive[e, i] = 0
            if not alive[e, i]:
                continue
            a = act[e, i]
            r, c = pos[e, i, 0] + DR[a], pos[e, i, 1] + DC[a]
            if 0 <= r < H and 0 <= c < W and wall[e, r, c] == 0:
                pos[e, i, 0], pos[e, i, 1] = r, c
                head[e, i] = a
            else:
                bumps[e] += 1
        for i in range(N):
            if alive[e, i]:
                n, h = _look(e, i, S, scan, wallk, team, wall, tgt, found, pos, p_mis)
                new_cells[e] += n
                own_cells[e, i] = n
                hits[e] += h
        _radio(e, scan, wallk, epoch, pos, alive, heard, heard_t, t[e], comm[e])


# --------------------------------------------------------------- observations
@njit(cache=True)
def _bfs(block, src, r0, c0, dist, q):
    """Multi-source distance to ``src``; stops once drone cell + neighbours are known."""
    H, W = block.shape
    tail = 0
    for r in range(H):
        for c in range(W):
            if src[r, c] and not block[r, c]:
                dist[r, c] = 0
                q[tail] = r * W + c
                tail += 1
            else:
                dist[r, c] = INF
    head = 0
    stop = INF
    while head < tail:
        r, c = q[head] // W, q[head] % W
        head += 1
        d = dist[r, c]
        if d > stop:
            break
        if r == r0 and c == c0:
            stop = d + 1
        for a in range(4):
            rr, cc = r + DR[a], c + DC[a]
            if 0 <= rr < H and 0 <= cc < W and not block[rr, cc] and dist[rr, cc] == INF:
                dist[rr, cc] = d + 1
                q[tail] = rr * W + cc
                tail += 1


@njit(cache=True)
def _views(scan, wall, r0, c0, i, N, hr, hc, ht, now, sector, loc, coa):
    """Egocentric fine and coarse maps from one belief (or from the true state)."""
    H, W = scan.shape
    half = CROP // 2
    loc[:] = 0
    coa[:] = 0
    for y in range(CROP):
        for x in range(CROP):
            r, c = r0 + y - half, c0 + x - half
            if not (0 <= r < H and 0 <= c < W) or wall[r, c]:
                loc[0, y, x] = 1
                loc[1, y, x] = 1
            elif scan[r, c]:
                loc[1, y, x] = 1
    area = 1.0 / (POOL * POOL)
    hp = POOL // 2
    for y in range(CROP):
        for x in range(CROP):
            rr, cc = r0 + (y - half) * POOL - hp, c0 + (x - half) * POOL - hp
            un, out, mine = 0, 0, 0
            for r in range(rr, rr + POOL):
                for c in range(cc, cc + POOL):
                    if not (0 <= r < H and 0 <= c < W) or wall[r, c]:
                        out += 1
                    elif not scan[r, c]:
                        un += 1
                        if sector[r, c] == i:
                            mine += 1
            coa[0, y, x], coa[1, y, x], coa[2, y, x] = un * area, out * area, mine * area
    for j in range(N):
        if j == i:
            continue
        w = np.float32(max(0.0, 1.0 - (now - ht[j]) / STALE))
        if w <= 0:
            continue
        y, x = hr[j] - r0 + half, hc[j] - c0 + half
        if 0 <= y < CROP and 0 <= x < CROP:
            loc[2, y, x] = max(loc[2, y, x], w)
        y = (hr[j] - r0 + hp + half * POOL) // POOL
        x = (hc[j] - c0 + hp + half * POOL) // POOL
        if 0 <= y < CROP and 0 <= x < CROP:
            coa[3, y, x] = min(1.0, coa[3, y, x] + w)


@njit(parallel=True, cache=True)
def _observe(live, wall, sector, scan, wallk, team, pos, head, alive, heard, heard_t, epoch, t,
             free, comm, loc, coa, feat, legal, cloc, ccoa, cfeat, want_critic):
    E, N, H, W = scan.shape
    for e in prange(E):
        if not live[e]:
            continue
        dist = np.empty((H, W), dtype=np.int64)
        q = np.empty(H * W, dtype=np.int64)
        src = np.empty((H, W), dtype=np.uint8)
        now_t = np.full(N, t[e], dtype=np.int64)
        for j in range(N):
            if not alive[e, j]:
                now_t[j] = t[e] - STALE
        for i in range(N):
            r0, c0 = pos[e, i, 0], pos[e, i, 1]
            f = feat[e, i]
            f[:] = 0
            for a in range(NUM_ACTIONS):
                r, c = r0 + DR[a], c0 + DC[a]
                ok = 0 <= r < H and 0 <= c < W and wallk[e, i, r, c] == 0
                legal[e, i, a] = ok
                f[a] = ok
            if not alive[e, i]:
                loc[e, i] = 0
                coa[e, i] = 0
                continue
            left = 0
            for which in range(3):
                n_src = 0
                for r in range(H):
                    for c in range(W):
                        ok = scan[e, i, r, c] == 0 and wallk[e, i, r, c] == 0
                        if ok and which == 0:
                            left += 1
                        if ok and which == 1:   # nearer to me than to any teammate I hear
                            mine = abs(r - r0) + abs(c - c0)
                            for j in range(N):
                                if j != i and t[e] - heard_t[e, i, j] < STALE:
                                    d = abs(r - heard[e, i, j, 0]) + abs(c - heard[e, i, j, 1])
                                    if d < mine or (d == mine and j < i):
                                        ok = False
                                        break
                        if ok and which == 2:
                            ok = sector[r, c] == i
                        src[r, c] = ok
                        n_src += ok
                if n_src:
                    _bfs(wallk[e, i], src, r0, c0, dist, q)
                if which == 0 and (n_src == 0 or dist[r0, c0] == INF):
                    # everything reachable is scanned but a target was missed: sweep again
                    epoch[e, i] += 1
                    scan[e, i] = 0
                    for r in range(max(0, r0 - 1), min(H, r0 + 2)):
                        for c in range(max(0, c0 - 1), min(W, c0 + 2)):
                            scan[e, i, r, c] = 1
                    n_src = 0
                    for r in range(H):
                        for c in range(W):
                            src[r, c] = scan[e, i, r, c] == 0 and wallk[e, i, r, c] == 0
                            n_src += src[r, c]
                    left = n_src
                    _bfs(wallk[e, i], src, r0, c0, dist, q)
                base = (1 + which) * NUM_ACTIONS
                if n_src and dist[r0, c0] < INF:
                    f[PER_ACTION * NUM_ACTIONS + which] = 1
                    best = INF
                    for a in range(NUM_ACTIONS):
                        if legal[e, i, a]:
                            best = min(best, dist[r0 + DR[a], c0 + DC[a]])
                    for a in range(NUM_ACTIONS):
                        d = dist[r0 + DR[a], c0 + DC[a]] - best if legal[e, i, a] else 3
                        f[base + a] = min(d, 3) / 3.0
                    if which == 0:
                        f[PER_ACTION * NUM_ACTIONS + 3] = min(best, 30) / 30.0
            for a in range(NUM_ACTIONS):
                if legal[e, i, a]:
                    g = 0
                    rr, cc = r0 + DR[a], c0 + DC[a]
                    for r in range(max(0, rr - 1), min(H, rr + 2)):
                        for c in range(max(0, cc - 1), min(W, cc + 2)):
                            g += scan[e, i, r, c] == 0
                    f[4 * NUM_ACTIONS + a] = g / 3.0
                f[5 * NUM_ACTIONS + a] = a == head[e, i] and a < 4
            k = PER_ACTION * NUM_ACTIONS + 4
            contact = 0
            for j in range(N):
                contact += j != i and heard_t[e, i, j] == t[e]
            f[k] = left / float(H * W)
            f[k + 1] = contact / max(1.0, N - 1.0)
            f[k + 2] = (i + 0.5) / N
            f[k + 3] = comm[e] / (comm[e] + 8.0)
            f[k + 4] = min(epoch[e, i], 2) / 2.0
            _views(scan[e, i], wallk[e, i], r0, c0, i, N, heard[e, i, :, 0], heard[e, i, :, 1],
                   heard_t[e, i], t[e], sector, loc[e, i], coa[e, i])
            if want_critic:
                _views(team[e], wall[e], r0, c0, i, N, pos[e, :, 0], pos[e, :, 1], now_t, t[e],
                       sector, cloc[e, i], ccoa[e, i])
                tot = 0
                for r in range(H):
                    for c in range(W):
                        tot += team[e, r, c] and not wall[e, r, c]
                nal = 0
                for j in range(N):
                    nal += alive[e, j]
                cfeat[e, i, 0] = 1.0 - tot / free[e]
                cfeat[e, i, 1] = nal / N
                cfeat[e, i, 2] = t[e] / 300.0


@dataclass
class SimConfig:
    size: int = 30
    num_agents: int = 4
    num_targets: int = 10
    density: float = 0.10
    rooms_prob: float = 0.5
    comm: tuple = (999.0,)          # sampled once per mission
    fail_prob: float = 0.0
    p_mis: float = 0.05
    max_steps: int = 900
    # reward. Only cells new to the TEAM pay, so re-scanning a teammate's area earns nothing.
    # credit = 0: every drone gets the team average; credit = 1: each is paid for its own cells.
    credit: float = 1.0
    r_cover: float = 5.0            # paid out over full coverage of the map
    r_target: float = 0.5
    r_time: float = -0.1
    # Training objective. Targets are uniform and unknown, so the chance that all M are found once
    # a fraction c of the map is scanned is about c**M, and the expected mission length is the sum
    # over time of (1 - c_t**M). With expected=True the time cost is that quantity: the same goal,
    # minus the luck of where the targets were hidden. The mission then ends at 99% coverage.
    expected: bool = False


class VecSAR:
    """``num_envs`` independent missions stepped in parallel."""

    def __init__(self, cfg: SimConfig, num_envs: int, seed: int = 0, critic: bool = False,
                 autoreset: bool = True):
        E, N, H = num_envs, cfg.num_agents, cfg.size
        self.cfg, self.E, self.N = cfg, E, N
        self.critic, self.autoreset = critic, autoreset
        # the stream depends only on (seed, index): same seeds give the same missions
        self.S = (np.arange(E, dtype=np.uint64) + np.uint64(1)) * np.uint64(1_000_003) \
            + np.uint64(seed) * np.uint64(7_777_777_777)
        u8, i64, f32 = np.uint8, np.int64, np.float32
        self.wall = np.zeros((E, H, H), u8)
        self.sector = np.zeros((H, H), i64)
        _make_sectors(self.sector, N)
        self.scan = np.zeros((E, N, H, H), u8)
        self.wallk = np.zeros((E, N, H, H), u8)
        self.team = np.zeros((E, H, H), u8)
        self.tgt = np.zeros((E, H, H), u8)
        self.found = np.zeros(E, i64)
        self.pos = np.zeros((E, N, 2), i64)
        self.head = np.zeros((E, N), i64)
        self.alive = np.ones((E, N), u8)
        self.fail_t = np.zeros((E, N), i64)
        self.heard = np.zeros((E, N, N, 2), i64)
        self.heard_t = np.zeros((E, N, N), i64)
        self.epoch = np.zeros((E, N), i64)
        self.t = np.zeros(E, i64)
        self.free = np.ones(E, i64)
        self.comm = np.zeros(E)
        self.live = np.ones(E, u8)
        self.bumps = np.zeros(E, i64)
        self.new_cells = np.zeros(E, i64)
        self.own_cells = np.zeros((E, N), i64)
        self.hits = np.zeros(E, i64)
        self.loc = np.zeros((E, N, LOCAL_CH, CROP, CROP), f32)
        self.coa = np.zeros((E, N, COARSE_CH, CROP, CROP), f32)
        self.feat = np.zeros((E, N, N_FEAT), f32)
        self.legal = np.zeros((E, N, NUM_ACTIONS), np.bool_)
        self.cloc = np.zeros_like(self.loc)
        self.ccoa = np.zeros_like(self.coa)
        self.cfeat = np.zeros((E, N, 3), f32)
        self._reset(np.ones(E, u8))
        self._observe()

    def _reset(self, mask):
        c = self.cfg
        _reset_many(mask, self.S, self.wall, self.sector, self.scan, self.wallk, self.team, self.tgt,
                    self.found, self.pos, self.head, self.alive, self.fail_t, self.heard,
                    self.heard_t, self.epoch, self.t, self.free, self.comm,
                    np.asarray(c.comm, dtype=np.float64), c.rooms_prob, c.density, c.num_targets,
                    c.p_mis, c.fail_prob)
        self.bumps[mask.astype(bool)] = 0

    def _observe(self):
        _observe(self.live, self.wall, self.sector, self.scan, self.wallk, self.team, self.pos,
                 self.head, self.alive, self.heard, self.heard_t, self.epoch, self.t, self.free,
                 self.comm, self.loc, self.coa, self.feat, self.legal, self.cloc, self.ccoa,
                 self.cfeat, self.critic)

    def coverage(self):
        return ((self.team == 1) & (self.wall == 0)).sum((1, 2)) / self.free

    def step(self, act):
        """Returns (reward per drone, finished, truncated). Finished missions restart."""
        c = self.cfg
        _step_many(act.astype(np.int64), self.live, self.S, self.wall, self.scan, self.wallk,
                   self.team, self.tgt, self.found, self.pos, self.head, self.alive, self.fail_t,
                   self.heard, self.heard_t, self.epoch, self.t, self.comm, c.p_mis,
                   self.new_cells, self.own_cells, self.hits, self.bumps)
        cells = (1 - c.credit) * self.new_cells[:, None] + c.credit * self.N * self.own_cells
        rew = c.r_cover * cells / self.free[:, None]
        if c.expected:
            cov = self.coverage()
            rew = rew + c.r_time * (1.0 - cov[:, None] ** c.num_targets)
            term = cov >= 0.99
        else:
            rew = rew + c.r_target * self.hits[:, None] + c.r_time
            term = self.found >= c.num_targets
        lost = self.alive.sum(1) == 0
        trunc = ((self.t >= c.max_steps) | lost) & ~term
        done = term | trunc
        if self.autoreset:
            if done.any():
                self._reset(done.astype(np.uint8))
        else:
            self.live[done] = 0
        self._observe()
        return rew.astype(np.float32), term, trunc
