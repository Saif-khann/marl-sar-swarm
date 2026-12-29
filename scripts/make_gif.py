"""Side-by-side animation for the README: same mission, planner on the left, learned policy on the right.

    python scripts/make_gif.py --run runs/distill_s0
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from build_viewer import pick  # noqa: E402
from marl_sar.evaluate import CONDITIONS, load_actor  # noqa: E402
from marl_sar.replay import record  # noqa: E402

S, PAD, TOP = 13, 16, 58
DRONE = ["#e0a100", "#1f8fd6", "#e0558c", "#5e9b2f"]


def font(size):
    import matplotlib
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size)


def panel(d, rep, t, x0, title, f1, f2):
    n, t = rep["size"], min(t, rep["steps"])
    found = sum(0 <= w <= t for _, _, w in rep["targets"])
    d.text((x0, 10), title, font=f1, fill="#191919")
    done = "  finished" if t == rep["steps"] else ""
    d.text((x0, 32), f"step {t}   found {found}/{len(rep['targets'])}{done}", font=f2, fill="#555555")
    for k in range(n * n):
        r, c = divmod(k, n)
        seen = 0 <= rep["seen"][k] <= t
        col = ("#59666d" if seen else "#36434a") if rep["wall"][k] else ("#dfe8dc" if seen else "#46555d")
        d.rectangle([x0 + c * S, TOP + r * S, x0 + c * S + S - 2, TOP + r * S + S - 2], fill=col)
    for r, c, w in rep["targets"]:
        x, y = x0 + c * S + S // 2 - 1, TOP + r * S + S // 2 - 1
        if 0 <= w <= t:
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill="#f05a00")
        else:
            d.ellipse([x - 3, y - 3, x + 3, y + 3], outline="#f0a060")
    for i, (r, c) in enumerate(rep["path"][t]):
        x, y = x0 + c * S + S // 2 - 1, TOP + r * S + S // 2 - 1
        col = DRONE[i % 4] if rep["alive"][t][i] else "#c22b2b"
        d.rectangle([x - S - S // 2, y - S - S // 2, x + S + S // 2, y + S + S // 2], outline=col, width=2)
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=col, outline="white", width=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--condition", default="radio_8")
    p.add_argument("--planner", default="sector")
    p.add_argument("--out", default=str(ROOT / "results/figures/mission.gif"))
    a = p.parse_args()
    actor = load_actor(a.run)
    m, saved = pick(actor, a.condition, a.planner)
    left, right = record(a.planner, CONDITIONS[a.condition], m), record(actor, CONDITIONS[a.condition], m)
    assert (left["steps"], right["steps"]) == saved, "replay differs from the measured flight"
    w, f1, f2, frames = left["size"] * S, font(15), font(13), []
    end = max(left["steps"], right["steps"])
    for t in list(range(0, end + 1)) + [end] * 14:
        im = Image.new("RGB", (2 * w + 3 * PAD, TOP + w + PAD), "white")
        d = ImageDraw.Draw(im)
        panel(d, left, t, PAD, "Assigned-sector planner" if a.planner == "sector" else a.planner, f1, f2)
        panel(d, right, t, 2 * PAD + w, "Learned policy", f1, f2)
        frames.append(im.quantize(48))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=90, loop=0)
    print("mission", m, "steps", left["steps"], right["steps"], "->", a.out, Path(a.out).stat().st_size // 1024, "KB")
