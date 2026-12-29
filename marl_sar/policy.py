"""Decentralised actor and centralised critic.

The actor starts from planner knowledge and learns a correction to it
("residual policy learning", Silver et al. 2018, arXiv:1812.06298):

    logits = w(belief) . planner_features(action)  +  net(belief)

The planner features say, for each move, how much closer it brings the drone to
the nearest unscanned cell anywhere, in its Voronoi region, and in its assigned
sector, and how many new cells it scans. ``w(belief) = w0 + gate(belief)`` lets the
drone decide moment by moment which planner to trust. ``w0`` reproduces a soft
hybrid planner, and both ``gate`` and the last layer of ``net`` start at zero, so
training begins at planner level instead of from random motion. All drones share
one set of weights.

Variants (ablations)
    residual   everything above
    scratch    same maps, but no planner distances, no gain hint and no prior
    local      scratch, and the maps are cut to the drone's own 3x3 view. This is
               close to what the original thesis agent worked from.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .planners import plan
from .sim import COARSE_CH, CROP, LOCAL_CH, N_FEAT, N_GLOBAL, NUM_ACTIONS, PER_ACTION

A = NUM_ACTIONS
VARIANTS = ("residual", "scratch", "local")


def _init(layer, gain=2 ** 0.5):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Encoder(nn.Module):
    def __init__(self, n_scalar: int, hidden: int = 128):
        super().__init__()

        def tower(ch):
            return nn.Sequential(_init(nn.Conv2d(ch, 16, 3, stride=2)), nn.ReLU(),
                                 _init(nn.Conv2d(16, 32, 3, stride=1)), nn.ReLU(), nn.Flatten())
        self.fine, self.coarse = tower(LOCAL_CH), tower(COARSE_CH)
        n = 2 * 32 * 3 * 3
        self.mix = nn.Sequential(_init(nn.Linear(n + n_scalar, hidden)), nn.ReLU(),
                                 _init(nn.Linear(hidden, hidden)), nn.ReLU())

    def forward(self, loc, coa, scalars):
        return self.mix(torch.cat([self.fine(loc), self.coarse(coa), scalars], -1))


class Actor(nn.Module):
    def __init__(self, variant: str = "residual", hidden: int = 128, scale: str = "logits"):
        """``scale="steps"`` is for distill.py, whose outputs are measured in mission steps."""
        super().__init__()
        assert variant in VARIANTS
        self.variant = variant
        self.stay_cost = 0.5 if scale == "steps" else 3.0
        self.enc = Encoder(N_FEAT, hidden)
        self.head = _init(nn.Linear(hidden, A), 0.01)
        if variant == "residual":
            nn.init.zeros_(self.head.weight)
            self.gate = nn.Linear(hidden, 5)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        # weights on: near distance, voronoi distance, sector distance, gain, same heading
        w = torch.tensor([0.0, 0.0, 9.0, 2.0, 0.6]) * (0.15 if scale == "steps" else 1.0) if variant == "residual" else torch.zeros(5)
        self.prior = nn.Parameter(w, requires_grad=variant == "residual")
        keep = torch.ones(N_FEAT)
        if variant != "residual":
            keep[A:5 * A] = 0.0                       # planner distances and gain
            keep[PER_ACTION * A:PER_ACTION * A + 4] = 0.0
        self.register_buffer("keep", keep)
        window = torch.ones(1, 1, CROP, CROP)
        if variant == "local":
            window.zero_()
            m = CROP // 2
            window[..., m - 1:m + 2, m - 1:m + 2] = 1.0
        self.register_buffer("window", window)

    def forward(self, loc, coa, feat, legal):
        x = feat * self.keep
        if self.variant == "local":
            loc, coa = loc * self.window, coa * 0.0
        h = self.enc(loc, coa, x)
        logits = self.head(h)
        if self.variant == "residual":
            f = feat[:, :PER_ACTION * A].reshape(-1, PER_ACTION, A)
            has = feat[:, PER_ACTION * A:PER_ACTION * A + 3]
            w = (self.prior + self.gate(h)).unsqueeze(-1)
            near = f[:, 1]                       # a planner with nothing left to do falls back
            voro = torch.where(has[:, 1:2] > 0, f[:, 2], near)       # to the nearest cell,
            sect = torch.where(has[:, 2:3] > 0, f[:, 3], voro)       # exactly as in planners.py
            logits = logits - w[:, 0] * near - w[:, 1] * voro - w[:, 2] * sect \
                + w[:, 3] * f[:, 4] + w[:, 4] * f[:, 5]
            stay = torch.zeros_like(logits)
            stay[:, 4] = self.stay_cost
            logits = logits - stay
        return logits.masked_fill(~legal, -1e9)


class Critic(nn.Module):
    """Centralised value function. Used in training only, never in flight."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.enc = Encoder(N_FEAT + 3, hidden)
        self.head = _init(nn.Linear(hidden, 1), 1.0)

    def forward(self, cloc, ccoa, feat, cfeat):
        return self.head(self.enc(cloc, ccoa, torch.cat([feat, cfeat], -1))).squeeze(-1)


def choose(actor, loc, coa, feat, legal, rng) -> np.ndarray:
    """The move each drone flies. Uses only that drone's own belief.

    With ``actor.margin`` > 0 a drone leaves the assigned-sector planner's move only when the
    network predicts a saving larger than the margin (in mission steps). Predicted savings
    contain noise; always taking the largest one means following the luckiest error.
    """
    with torch.no_grad():
        score = actor(*(torch.from_numpy(x) for x in (loc, coa, feat, legal))).numpy()
    if getattr(actor, "margin", 0.0) > 0:
        safe = plan("sector", feat, rng)
        score[np.arange(len(safe)), safe] += actor.margin
    return score.argmax(-1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
