"""Build replay_3d.html: a single offline file that replays real evaluation missions in 3D.

    python scripts/build_viewer.py --run runs/distill_s0

Both sides of every scene are the same held-out mission. Missions are picked by a
fixed rule, not by hand: the one whose saving is the MEDIAN of the first 100, so
what you see is a typical result and not the best one.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from marl_sar.evaluate import CONDITIONS, fly, load_actor  # noqa: E402
from marl_sar.replay import record  # noqa: E402

SCENES = [
    ("radio_8", "sector", "Short-range radio", "Assigned-sector planner",
     "Four drones that can talk only within 8 cells (blue lines), against the strongest hand-written planner."),
    ("radio_none", "sector", "No radio", "Assigned-sector planner",
     "Four drones that never hear each other after take-off, against the strongest hand-written planner."),
    ("radio_none", "greedy", "No radio, textbook planner", "Nearest-cell planner",
     "The textbook rule, fly to the nearest unsearched cell, breaks down when drones cannot talk."),
    ("radio_full", "sector", "Perfect radio", "Assigned-sector planner",
     "Four drones that always share everything, against the strongest hand-written planner."),
    ("failures", "sector", "Drones fail mid-mission", "Assigned-sector planner",
     "Each drone has a 25% chance of dropping out (red). Nobody is told."),
    ("drones_8", "sector", "Eight drones, trained with four", "Assigned-sector planner",
     "The policy was trained only with four drones and is flown here with eight."),
]


def pick(actor, cond, planner):
    a, b = fly(planner, CONDITIONS[cond], 100), fly(actor, CONDITIONS[cond], 100)
    gain = a["steps"] - b["steps"]
    ok = (a["success"] == 1) & (b["success"] == 1)
    if cond == "failures":                    # show a mission in which somebody does fail
        from marl_sar.evaluate import EVAL_SEED
        from marl_sar.sim import SimConfig, VecSAR
        env = VecSAR(SimConfig(**CONDITIONS[cond]), 100, seed=EVAL_SEED)
        ok &= (env.fail_t < 80).sum(1) == 1
    idx = np.flatnonzero(ok)[: len(np.flatnonzero(ok)) // 2 * 2 - 1]     # odd count: a true median exists
    m = int(idx[np.argsort(gain[idx], kind="stable")[len(idx) // 2]])
    return m, (int(a["steps"][m]), int(b["steps"][m]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--name", default="Learned policy")
    p.add_argument("--out", default=str(ROOT / "replay_3d.html"))
    a = p.parse_args()
    actor, data = load_actor(a.run), []
    for cond, planner, title, pname, about in SCENES:
        m, saved = pick(actor, cond, planner)
        left, right = record(planner, CONDITIONS[cond], m), record(actor, CONDITIONS[cond], m)
        assert (left["steps"], right["steps"]) == saved, "replay differs from the measured flight"
        data.append(dict(title=title, about=f"{about} Same map and targets on both sides; held-out mission "
                         f"{m}, chosen because its difference is the median.",
                         left=left, right=right, leftName=pname, rightName=a.name))
        print(f"{cond:11s} mission {m:3d}: {pname} {left['steps']} steps, {a.name} {right['steps']} steps")
    html = (ROOT / "viewer/template.html").read_text(encoding="utf-8")
    code = (ROOT / "viewer/bundle.js").read_text(encoding="utf-8")
    html = html.replace("/*DATA*/[]", json.dumps(data, separators=(",", ":")))
    html = html.replace("/*CODE*/", code)
    Path(a.out).write_text(html, encoding="utf-8")
    print("wrote", a.out, f"{len(html) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
