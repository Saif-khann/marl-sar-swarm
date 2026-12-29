# Decentralised Drone Swarm Search

Cooperative multi-target search under partial observability, limited communication and agent failure, using counterfactual rollouts distilled into a decentralised policy.

[Technical report](report/report.pdf) · [Interactive 3D replay](https://saif-khann.github.io/marl-sar-swarm/replay_3d.html) · [Full results](results/summary.md)

![Assigned-sector planner and learned policy on the same mission](results/figures/mission.gif)

## Overview

- **Task.** A Dec-POMDP: *N* drones search an unknown grid for *M* hidden targets. Each drone senses a 3x3 neighbourhood and acts on its own belief map. Beliefs merge only within radio range, and drones may fail without notice.
- **Method.** A simulator measures the effect of each candidate move by replaying the same mission. A 107k-parameter network regresses those effects from the drone's local belief. Execution needs no search and no central controller.
- **Result.** 8 to 12% faster than the strongest hand-written planner with full, short-range and no communication, and under 25% drone failure.

## Results

<!-- TABLE -->
| Condition | Nearest cell | Voronoi | Assigned sectors | MAPPO | Learned (ours) | Ours against the best planner |
|---|---:|---:|---:|---:|---:|---:|
| Full radio | 116.6 | 109.4 | 105.2 | 104.7 | **97.1** | -7.8% [-10.5, -4.9] |
| Radio range 8 | 119.6 | 113.3 | 105.9 | 105.8 | **95.9** | -9.4% [-11.7, -7.1] |
| Radio range 4 | 139.2 | 131.6 | 109.9 | 112.0 | **99.5** | -9.2% [-11.6, -6.7] |
| No radio | 214.0 | 214.0 | 115.5 | 128.1 | **106.1** | -8.1% [-11.0, -5.2] |
| Drone failures (25%) | 147.6 | 140.8 | 142.4 | 136.3 | **124.1** | -11.9% [-14.8, -9.0] |
| 2 drones | 224.1 | 219.0 | 205.2 | 197.2 | **186.2** | -9.3% [-12.0, -6.3] |
| 6 drones | 91.1 | 81.5 | 75.8 | 75.1 | **71.2** | -6.1% [-8.6, -3.6] |
| 8 drones | 76.7 | 68.6 | 60.6 | 61.1 | **59.0** | -2.6% [-5.1, -0.1] |
| 20x20 map | 55.1 | 51.9 | 48.7 | 47.9 | **45.8** | -6.0% [-9.7, +1.4] |
| 45x45 map | 274.6 | 258.4 | 239.0 | 233.3 | **218.3** | -8.4% [-10.8, -5.9] |

Mean steps to locate all ten targets (lower is better) over 400 held-out missions per condition and three training seeds. Brackets: 95% bootstrap interval over missions and seeds, paired by mission, against the strongest planner in that row. Rows from "2 drones" down are zero-shot; training used four drones on 30x30 maps.
<!-- /TABLE -->

![Change in mission length against the strongest planner](results/figures/gain.png)

## Method

**Objective.** With uniformly distributed targets and scanned fraction $c_t$, the expected mission length is approximately

$$J = \sum_t \left(1 - c_t^{M}\right)$$

**Teacher.** For drone $i$ and each legal move $a$, the rest of the mission is simulated from the true state under a base planner, giving $J_i(a)$. The training target is the saving relative to the average legal move:

$$\Delta_i(a) = \bar{J}_i - J_i(a)$$

**Student.** A shared network $\hat{\Delta}_\theta(b_i, a)$ is fitted to these targets from the local belief $b_i$, with DAgger-style data collection and eight-fold symmetry augmentation.

**Execution.** A drone leaves the planner's move $a^{p}$ only for a predicted saving above the margin $m = 0.1$ steps:

$$a_i = \arg\max_a \left[ \hat{\Delta}_\theta(b_i, a) + m \cdot \mathbf{1}(a = a^{p}) \right]$$

**Baselines.** Nearest-cell, Voronoi, assigned-sector and sector + Voronoi planners; MAPPO with the same inputs; MAPPO restricted to the 3x3 view.

## Installation

Requires Python 3.10+. No GPU needed.

```bash
git clone https://github.com/Saif-khann/marl-sar-swarm.git
cd marl-sar-swarm
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Usage

```bash
# evaluate the trained policies
python -m marl_sar.evaluate --runs runs/distill_s0 runs/distill_s1 runs/distill_s2 --out my_results

# train one policy
python -m marl_sar.distill --seed 0 --out runs/my_run_s0

# train the MAPPO baseline
python -m marl_sar.train --variant residual --seed 0 --out runs/my_mappo_s0
```

`scripts/run_all.py` runs the full experiment grid and skips finished runs; remove `runs/` first to retrain everything.

## Repository structure

```
marl_sar/
  sim.py         vectorised simulator (Numba)
  planners.py    hand-written planners
  rollout.py     counterfactual teacher
  distill.py     student training
  policy.py      network and execution rule
  train.py       MAPPO baseline
  evaluate.py    paired evaluation
  replay.py      mission recording
scripts/         experiment grid, figures, 3D viewer
tests/           unit and integration tests
runs/            trained policies, configurations, logs
results/         per-mission data, tables, figures
report/          technical report and LaTeX source
viewer/          source of the 3D replay
```

## Limitations

Grid world without flight dynamics, localisation error or battery limits. Communication is lossless within range. The policy builds on the assigned-sector planner and needs the map and team size before take-off. See the [report](report/report.pdf) for details.

## Acknowledgements

Extends the B.E. major project *Decentralized Multi-Agent Reinforcement Learning for Autonomous Drone Swarm Coordination in Search and Rescue Operations* (MJCET, Osmania University, 2025-26) by Mohammed Muzammil Ahmed, Mohammed Junaid Atif and Saifur Rehman Khan, supervised by Prof. Uma N. Dulhare. The simulator, method and results in this repository are new.
