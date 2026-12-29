"""Hand-written planners. They read the same per-drone features as the learned policy.

random_legal  uniform over legal moves
greedy        walk to the nearest cell I believe is unscanned
voronoi       same, but first the cells that are nearer to me than to any teammate I hear
sector        same, but first the cells in a wedge assigned to me before take-off (needs no radio)
hybrid        my sector first, then my Voronoi region, then the nearest cell anywhere

Ties are broken by how many new cells the move scans, then by keeping the
current heading, then at random. These tie-breaks make the planners noticeably
stronger than the textbook version, which is the point: a learned policy that
only beats a weak baseline has shown nothing.
"""
from __future__ import annotations

import numpy as np

from .sim import NUM_ACTIONS, PER_ACTION

A = NUM_ACTIONS
_ORDER = {"greedy": (0,), "voronoi": (1, 0), "sector": (2, 0), "hybrid": (2, 1, 0)}
PLANNERS = ("random_legal", "greedy", "voronoi", "sector", "hybrid")


def plan(name: str, feat: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    legal = feat[..., :A] > 0
    noise = rng.random(legal.shape)
    if name == "random_legal":
        score = noise - 10.0 * (np.arange(A) == 4)
        return np.where(legal, score, -np.inf).argmax(-1)
    dist = feat[..., A:2 * A]
    for k in reversed(_ORDER[name]):         # the first non-empty region in the order wins
        has = feat[..., PER_ACTION * A + k:PER_ACTION * A + k + 1] > 0
        dist = np.where(has, feat[..., (1 + k) * A:(2 + k) * A], dist)
    gain, same = feat[..., 4 * A:5 * A], feat[..., 5 * A:6 * A]
    score = -1000.0 * dist + 10.0 * gain + 1.0 * same + 0.01 * noise
    return np.where(legal, score, -np.inf).argmax(-1)
