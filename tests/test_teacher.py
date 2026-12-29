import numpy as np
import torch

from marl_sar.distill import SYM, parse, targets, train, transform
from marl_sar.evaluate import fly, load_actor
from marl_sar.planners import plan
from marl_sar.policy import Actor, choose
from marl_sar.rollout import costs
from marl_sar.sim import NUM_ACTIONS, PER_ACTION, SimConfig, VecSAR


def flying(comm=8.0, steps=25, envs=6):
    env, rng = VecSAR(SimConfig(comm=(comm,)), envs, seed=11, autoreset=False), np.random.default_rng(0)
    for _ in range(steps):
        env.step(plan("sector", env.feat, rng))
    return env, rng


def test_rollouts_leave_the_mission_untouched_and_are_repeatable():
    env, rng = flying()
    before = {k: getattr(env, k).copy() for k in ("scan", "wallk", "team", "pos", "alive", "heard", "epoch", "t")}
    joint = plan("sector", env.feat, rng)
    a = costs(env, [0, 1, 2], [0, 1, 3], joint)
    b = costs(env, [0, 1, 2], [0, 1, 3], joint)
    np.testing.assert_array_equal(a, b)
    assert all((getattr(env, k) == v).all() for k, v in before.items())


def test_rollout_cost_is_missing_exactly_for_illegal_moves():
    env, rng = flying()
    c = costs(env, range(env.E), [1] * env.E, plan("sector", env.feat, rng))
    np.testing.assert_array_equal(np.isnan(c), ~env.legal[:, 1])
    assert np.nanmin(c) > 0


def test_teacher_moves_shorten_missions():
    def mean_time(teach):
        env, rng = VecSAR(SimConfig(), 12, seed=21, autoreset=False), np.random.default_rng(0)
        while env.live.any():
            joint = plan("sector", env.feat, rng)
            for i in range(env.N if teach else 0):
                e = np.flatnonzero(env.live)
                c = costs(env, e, np.full(len(e), i), joint)
                now = c[np.arange(len(e)), joint[e, i]]        # move only for a real saving, never on a tie
                joint[e, i] = np.where(now - np.nanmin(c, 1) > 1e-9, np.nanargmin(c, 1), joint[e, i])
            env.step(joint)
        return env.t.mean()
    assert mean_time(True) < mean_time(False)


def test_symmetries_move_maps_and_actions_together():
    # put a wall in each of the four neighbour cells in turn; after any of the 8 symmetries the
    # blocked direction must still be the direction in which the picture shows the wall
    m = 5
    cell = {0: (m - 1, m), 1: (m + 1, m), 2: (m, m - 1), 3: (m, m + 1)}
    for a, (r, c) in cell.items():
        loc, coa = torch.zeros(1, 3, 11, 11), torch.zeros(1, 4, 11, 11)
        loc[0, 0, r, c] = 1
        legal = torch.ones(1, 5, dtype=torch.bool)
        legal[0, a] = False
        feat = torch.zeros(1, PER_ACTION * NUM_ACTIONS + 9)
        feat[0, :5] = legal.float()
        for k in range(len(SYM)):
            l2, _, f2, g2, y2 = transform(loc, coa, feat, legal, legal.float(), k)
            blocked = int((~g2[0]).nonzero())
            assert l2[0, 0][cell[blocked]] == 1 and f2[0, blocked] == 0 and y2[0, blocked] == 0


def test_targets_are_savings_relative_to_the_average_legal_move():
    cost = torch.tensor([[10.0, 12.0, float("nan"), 14.0, 12.0]])
    legal = torch.tensor([[True, True, False, True, True]])
    assert torch.allclose(targets(cost, legal), torch.tensor([[2.0, 0.0, 0.0, -2.0, 0.0]]))


def test_a_large_margin_gives_back_the_planner():
    env, rng = flying()
    x = [getattr(env, k).reshape((-1,) + getattr(env, k).shape[2:]) for k in ("loc", "coa", "feat", "legal")]
    net = Actor("residual", scale="steps")
    net.margin = 1e6
    a = choose(net, *x, np.random.default_rng(3))
    b = plan("sector", x[2], np.random.default_rng(3))
    assert (a == b).all()


def test_distillation_runs_end_to_end(tmp_path):
    train(parse(["--labels", "200", "--rounds", "2", "--epochs", "1", "--last-epochs", "1", "--batch", "32",
                 "--envs", "16", "--out", str(tmp_path / "d_s0")]))
    net = load_actor(tmp_path / "d_s0")
    assert net.margin > 0 and fly(net, dict(comm=(8.0,)), 4)["steps"].shape == (4,)
