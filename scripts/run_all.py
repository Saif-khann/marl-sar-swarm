"""Train every method on every seed, then evaluate. Safe to stop and start again:
finished runs are skipped.

    python scripts/run_all.py                    # what the report uses
    python scripts/run_all.py --seeds 0 1 2 3 4 --labels 600000     # bigger, for a faster machine

Methods
    distill       learning from counterfactual rollouts (the main method)
    mappo         MAPPO with the same network, inputs and planner prior
    mappo_local   MAPPO that sees only the 3x3 cells around the drone and gets no planner
                  help: close to what the original thesis agent worked from

The networks are small and the simulator runs on the CPU, so a GPU is not needed.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("distill", "mappo", "mappo_local")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--labels", type=int, default=160_000)
    p.add_argument("--steps", type=int, default=3_000_000, help="MAPPO experience, in drone decisions")
    p.add_argument("--missions", type=int, default=400)
    a = p.parse_args()
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    py, runs = [sys.executable, "-m"], []
    for m in a.methods:
        batch = []
        for s in a.seeds:
            out = ROOT / "runs" / f"{m}_s{s}"
            runs.append(str(out))
            if (out / "finished").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            if m == "distill":                      # already uses every core
                cmd = [*py, "marl_sar.distill", "--seed", str(s), "--labels", str(a.labels), "--out", str(out)]
            else:                                   # one core each, so all seeds run side by side
                cmd = [*py, "marl_sar.train", "--threads", "1", "--resume", "--seed", str(s), "--steps",
                       str(a.steps), "--variant", "local" if m == "mappo_local" else "residual", "--out", str(out)]
            print("start", out.name, flush=True)
            batch.append((out, subprocess.Popen(cmd, cwd=ROOT, env=env, stderr=subprocess.STDOUT,
                                                stdout=open(out / "log.txt", "a"))))
            limit = 1 if m == "distill" else max(1, (os.cpu_count() or 2) // 2 if (os.cpu_count() or 2) > 4 else 2)
            while len(batch) >= limit:
                out, proc = batch.pop(0)
                if proc.wait():
                    sys.exit(f"{out.name} failed, see {out / 'log.txt'}")
                (out / "finished").touch()
        for out, proc in batch:
            if proc.wait():
                sys.exit(f"{out.name} failed, see {out / 'log.txt'}")
            (out / "finished").touch()
    subprocess.check_call([*py, "marl_sar.evaluate", "--missions", str(a.missions), "--out",
                           str(ROOT / "results"), "--runs", *runs], cwd=ROOT)
    subprocess.check_call([sys.executable, str(ROOT / "scripts/make_figures.py")], cwd=ROOT)
