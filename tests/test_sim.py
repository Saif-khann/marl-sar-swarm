import numpy as np
import pytest
import torch

from marl_sar.planners import plan
from marl_sar.policy import VARIANTS, Actor, Critic
from marl_sar.sim import SimConfig, VecSAR


def roll(env, steps, name="greedy", seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        env.step(plan(name, env.feat, rng))
    return env


def test_every_free_cell_is_reachable_and_targets_are_on_free_cells():
    env = VecSAR(SimConfig(), 16, seed=3)
    for e in range(env.E):
        free = env.wall[e] == 0
        seen, stack = np.zeros_like(free), [(0, 0)]
        seen[0, 0] = True
        while stack:
            r, c = stack.pop()
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < 30 and 0 <= cc < 30 and free[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        assert (seen == free).all()
        assert not (env.tgt[e].astype(bool) & ~free).any()


def test_same_seed_gives_the_same_mission():
    a, b = (roll(VecSAR(SimConfig(), 8, seed=5, autoreset=False), 40) for _ in range(2))
    assert (a.wall == b.wall).all() and (a.pos == b.pos).all() and (a.team == b.team).all()


def test_no_radio_means_no_shared_knowledge():
    env = roll(VecSAR(SimConfig(comm=(0.0,)), 4, seed=1, autoreset=False), 30)
    for i in range(env.N):
        for j in range(env.N):
            if i != j:
                assert (env.heard_t[:, i, j] == 0).all()
    assert (env.scan[:, 0] != env.scan[:, 1]).any()


def test_full_radio_means_identical_beliefs():
    env = roll(VecSAR(SimConfig(comm=(999.0,)), 4, seed=1, autoreset=False), 30)
    assert (env.scan == env.scan[:, :1]).all() and (env.wallk == env.wallk[:, :1]).all()


def test_beliefs_never_contain_things_the_team_has_not_seen():
    env = roll(VecSAR(SimConfig(comm=(8.0,)), 8, seed=2, autoreset=False), 50)
    assert not (env.scan.astype(bool) & ~env.team[:, None].astype(bool)).any()
    assert not (env.wallk.astype(bool) & ~env.wall[:, None].astype(bool)).any()


def test_observation_does_not_depend_on_hidden_targets():
    env = roll(VecSAR(SimConfig(), 4, seed=2, autoreset=False), 5)
    before = [x.copy() for x in (env.loc, env.coa, env.feat)]
    env.tgt[:] = 0
    env._observe()
    assert all((x == y).all() for x, y in zip(before, (env.loc, env.coa, env.feat)))


def test_a_failed_drone_stops():
    env = VecSAR(SimConfig(fail_prob=1.0, comm=(0.0,)), 4, seed=0, autoreset=False)
    roll(env, 119)
    where = env.pos.copy()
    assert (env.alive == 0).all()
    roll(env, 3)
    assert (env.pos == where).all()


@pytest.mark.parametrize("name", ["greedy", "voronoi", "sector"])
def test_planners_finish_and_never_hit_walls(name):
    env = roll(VecSAR(SimConfig(), 16, seed=9, autoreset=False), 500, name)
    assert (env.found == 10).all() and env.bumps.sum() == 0


@pytest.mark.parametrize("variant", VARIANTS)
def test_networks_run_and_never_choose_an_illegal_move(variant):
    env = VecSAR(SimConfig(), 4, seed=0, critic=True)
    t = {k: torch.from_numpy(getattr(env, k)).flatten(0, 1) for k in
         ("loc", "coa", "feat", "legal", "cloc", "ccoa", "cfeat")}
    p = Actor(variant)(t["loc"], t["coa"], t["feat"], t["legal"]).softmax(-1)
    assert p.shape == (16, 5) and p[~t["legal"]].max() < 1e-6
    assert Critic()(t["cloc"], t["ccoa"], t["feat"], t["cfeat"]).shape == (16,)


def test_untrained_residual_policy_already_follows_the_sector_planner():
    env = VecSAR(SimConfig(), 64, seed=4)
    t = [torch.from_numpy(getattr(env, k)).flatten(0, 1) for k in ("loc", "coa", "feat", "legal")]
    mine = Actor("residual")(*t).argmax(-1).numpy()
    feat = env.feat.reshape(-1, env.feat.shape[-1])
    has = feat[:, 32:33] > 0
    dist = np.where(has, feat[:, 15:20], feat[:, 5:10])
    assert (dist[np.arange(len(mine)), mine] == 0).mean() > 0.95


def test_mappo_training_writes_a_checkpoint_that_can_be_flown(tmp_path):
    from marl_sar.evaluate import fly, load_actor
    from marl_sar.train import parse, train
    train(parse(["--steps", "2048", "--envs", "8", "--horizon", "16", "--minibatch", "256",
                 "--out", str(tmp_path / "x_s0")]))
    r = fly(load_actor(tmp_path / "x_s0"), dict(comm=(8.0,)), 4)
    assert r["success"].shape == (4,)
