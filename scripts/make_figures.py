"""Turn results/missions.csv into the tables and figures of the report.

    python scripts/make_figures.py

Statistics. All methods fly the same missions, so differences are paired by mission.
Intervals are 95% bootstrap intervals; for learned methods both the missions AND the
training seeds are resampled. The learned policy is always compared with whichever planner
did best in that condition, which is the comparison least favourable to it.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / "results" / "figures"
INK, SOFT, GRID = "#191919", "#666666", "#e3e3e3"
MAIN = "distill"
PLANNERS = ("greedy", "voronoi", "sector", "hybrid")
NAME = {"distill": "Learned (ours)", "distill_nomargin": "Ours without margin", "mappo": "MAPPO",
        "mappo_local": "MAPPO, 3x3 view", "greedy": "Nearest cell", "voronoi": "Voronoi",
        "sector": "Assigned sectors", "hybrid": "Sectors + Voronoi", "random_legal": "Random legal"}
COLOR = {"distill": "#257de0", "greedy": "#f47230", "voronoi": "#00b894", "sector": "#6a4ce2",
         "mappo": "#f2a600"}
COND = {"radio_full": "Full radio", "radio_8": "Radio range 8", "radio_4": "Radio range 4",
        "radio_none": "No radio", "failures": "Drone failures (25%)", "drones_2": "2 drones",
        "drones_6": "6 drones", "drones_8": "8 drones", "grid_20": "20x20 map", "grid_45": "45x45 map"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": SOFT, "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})


def load():
    d = defaultdict(lambda: defaultdict(dict))
    with open(ROOT / "results/missions.csv") as fh:
        for r in csv.DictReader(fh):
            d[r["condition"]][r["method"]].setdefault(r["seed"], []).append(
                (float(r["steps"]), int(r["success"]), float(r["coverage"])))
    return {c: {m: np.array([v[s] for s in sorted(v)]) for m, v in ms.items()} for c, ms in d.items()}


def boot(x, rng, n=4000):
    """x: seeds x missions. Resample both."""
    S, M = x.shape
    out = np.empty(n)
    for k in range(n):
        out[k] = x[rng.integers(0, S, S)][:, rng.integers(0, M, M)].mean()
    return np.percentile(out, [2.5, 97.5])


def tables(D):
    rng = np.random.default_rng(0)
    order = [m for m in ("random_legal", *PLANNERS, "mappo_local", "mappo", "distill_nomargin", MAIN)]
    lines = ["Mean steps until all 10 targets are found (lower is better; time limit 900). "
             "Brackets: 95% bootstrap interval.", "",
             "| Condition | " + " | ".join(NAME[m] for m in order) + " |",
             "|---|" + "---|" * len(order)]
    diffs, rows = {}, []
    for c in COND:
        if c not in D:
            continue
        cells = []
        for m in order:
            if m not in D[c]:
                cells.append("-")
                continue
            x = D[c][m][:, :, 0]
            lo, hi = boot(x, rng)
            cells.append(f"{x.mean():.1f} [{lo:.1f}, {hi:.1f}]")
            rows.append([c, m, x.shape[0], x.shape[1], f"{x.mean():.2f}", f"{lo:.2f}", f"{hi:.2f}",
                         f"{D[c][m][:, :, 1].mean():.4f}", " ".join(f"{v:.1f}" for v in x.mean(1))])
        lines.append(f"| {COND[c]} | " + " | ".join(cells) + " |")
        best = min(PLANNERS, key=lambda m: D[c][m][:, :, 0].mean())
        b = D[c][best][0, :, 0]
        x = D[c][MAIN][:, :, 0] - b
        lo, hi = boot(x, rng)
        diffs[c] = tuple(100 * v / b.mean() for v in (x.mean(), lo, hi)) + (best,)
    lines += ["", "Learned (ours) against the best planner in each condition, paired by mission "
              "(negative = learned is faster).", "", "| Condition | Best planner | Change in steps | 95% interval |",
              "|---|---|---|---|"]
    for c, (m, lo, hi, best) in diffs.items():
        lines.append(f"| {COND[c]} | {NAME[best]} | {m:+.1f}% | [{lo:+.1f}%, {hi:+.1f}%] |")
    (ROOT / "results/summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(ROOT / "results/summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "method", "seeds", "missions", "mean_steps", "ci_low", "ci_high", "success",
                    "mean_steps_by_seed"])
        w.writerows(rows)
    print("\n".join(lines))
    latex(D, diffs)
    return diffs


def latex(D, diffs):
    """report/table.tex, and the two blocks of README.md that hold results."""
    cols = ["greedy", "voronoi", "sector", "mappo", MAIN]
    head = {"greedy": "Nearest", "voronoi": "Voronoi", "sector": "Sectors", "mappo": "MAPPO", MAIN: "Ours"}
    tex = ["\\begin{tabular}{l" + "r" * len(cols) + "r}", "\\toprule",
           "Condition & " + " & ".join(head[c] for c in cols) + " & Ours vs best planner [95\\% interval] \\\\", "\\midrule"]
    md = ["| Condition | " + " | ".join(NAME[c] for c in cols) + " | Ours against the best planner |",
          "|---|" + "---:|" * (len(cols) + 1)]
    for c, (m, lo, hi, _) in diffs.items():
        if c == "drones_2":
            tex.append("\\midrule")
        v = [D[c][k][:, :, 0].mean() for k in cols]
        tex.append(COND[c].replace("%", "\\%").replace("x", "$\\times$" if c.startswith("grid") else "x") + " & "
                   + " & ".join(("\\textbf{%.1f}" if k == MAIN else "%.1f") % x for k, x in zip(cols, v))
                   + f" & ${m:+.1f}\\%$ [${lo:+.1f}$, ${hi:+.1f}$] \\\\")
        md.append(f"| {COND[c]} | " + " | ".join(("**%.1f**" if k == MAIN else "%.1f") % x for k, x in zip(cols, v))
                  + f" | {m:+.1f}% [{lo:+.1f}, {hi:+.1f}] |")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report/table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    a, b = "<!-- TABLE -->", "<!-- /TABLE -->"
    if a in text and b in text:
        note = ("Mean steps to locate all ten targets (lower is better) over 400 held-out missions per condition and "
                "three training seeds. Brackets: 95% bootstrap interval over missions and seeds, paired by mission, "
                "against the strongest planner in that row. Rows from \"2 drones\" down are zero-shot; training used "
                "four drones on 30x30 maps.")
        text = text[:text.index(a)] + a + "\n" + "\n".join(md) + "\n\n" + note + "\n" + text[text.index(b):]
        readme.write_text(text, encoding="utf-8")


def fig_radio(D):
    rng = np.random.default_rng(1)
    conds = ["radio_none", "radio_4", "radio_8", "radio_full"]
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    ends = []
    for m in ("greedy", "voronoi", "sector", MAIN):
        x = [D[c][m][:, :, 0] for c in conds]
        y = np.array([v.mean() for v in x])
        ci = np.array([boot(v, rng) for v in x])
        ax.fill_between(range(4), ci[:, 0], ci[:, 1], color=COLOR[m], alpha=0.13, lw=0)
        ax.plot(range(4), y, color=COLOR[m], lw=2, marker="o", ms=7, mec="white", mew=1.5, label=NAME[m])
        ends.append(y[-1])
    ax.set_xticks(range(4), ["No radio", "Range 4", "Range 8", "Full radio"])
    ax.set_ylabel("Steps to find all 10 targets")
    ax.set_ylim(bottom=80)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)
    save(fig, "radio")


def fig_gain(diffs):
    cs = [c for c in COND if c in diffs][::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    ax.axvline(0, color=SOFT, lw=1)
    for k, c in enumerate(cs):
        m, lo, hi, best = diffs[c]
        ax.plot([lo, hi], [k, k], color=COLOR[MAIN], lw=2, solid_capstyle="round")
        ax.plot(m, k, "o", color=COLOR[MAIN], ms=8, mec="white", mew=1.5)
        ax.annotate(f"{m:+.1f}%", (hi, k), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(range(len(cs)), [COND[c] for c in cs])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlabel("Change in steps against the best planner (left = learned is faster)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.margins(x=0.12)
    save(fig, "gain")


def fig_methods(D):
    """What each ingredient buys, averaged over the four radio settings."""
    rng = np.random.default_rng(2)
    conds = ["radio_none", "radio_4", "radio_8", "radio_full"]
    ms = ["sector", "mappo", "distill_nomargin", MAIN]
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    for k, m in enumerate(ms[::-1]):
        x = np.concatenate([D[c][m][:, :, 0] for c in conds], 1)
        lo, hi = boot(x, rng)
        ax.plot([lo, hi], [k, k], color=COLOR[MAIN], lw=2, solid_capstyle="round")
        if len(x) > 1:
            ax.plot(x.mean(1), [k - 0.27] * len(x), "|", color=SOFT, ms=7, mew=1.4)
        ax.plot(x.mean(), k, "o", color=COLOR[MAIN], ms=8, mec="white", mew=1.5)
        ax.annotate(f"{x.mean():.1f}", (hi, k), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(range(len(ms)), ["Best planner (sectors)" if m == "sector" else NAME[m] for m in ms[::-1]])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(-0.6, len(ms) - 0.5)
    ax.set_xlabel("Mean steps over the four radio settings (small ticks: single seeds)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.margins(x=0.1)
    save(fig, "methods")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    data = load()
    d = tables(data)
    fig_radio(data)
    fig_gain(d)
    fig_methods(data)
