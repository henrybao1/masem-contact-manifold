"""Figure 3: where does each hand part touch the tool?

Every contact (a hand part within 3 mm of the tool) on the unrolled tool surface: position along the tool's x axis
and angle around it. Rows hammer and glue, columns human and LyGra grasps; colour = hand part class.

    python -m image3.make_image3
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common.compute import load_tool
from common.config import TOOLS
from common.hand import DISTAL, PART_NAMES
from common.style import plt

OUT = Path(__file__).resolve().parent / "image3.png"
CLASS_COLOR = {"palm": "#0072B2", "thumb": "#D55E00", "finger proximal": "#009E73", "finger distal": "#E69F00"}
FAMILY_NAME = {"RTG": "human", "LyGra": "LyGra"}
INK, GRID = "#1A1A1A", "#E6E6E6"
MAX_POINTS = 6000   # contacts drawn per part class and panel (a seeded subsample beyond this)


def part_class(name: str) -> str:
    finger = name.split("_")[0]
    if finger in ("palm", "thumb"):
        return finger
    return "finger proximal" if name.endswith("_1") else "finger distal"


def title(tool: str, family: str, touching: np.ndarray, strength: np.ndarray) -> str:
    """Panel title: distinct grasps, mean fingertips touching and the median weakest-direction hold strength."""
    fingertips = round(float(touching[:, DISTAL].sum(1).mean()), 2)
    hold = np.percentile(strength.min(1), [10, 50, 90]).round(2)[1]
    return (f"{tool}, {FAMILY_NAME[family]} grasps ({len(touching)} distinct): fingertips touching "
            f"{fingertips:.1f} of 5, hold {hold:.1f}x weight")


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharey=True)
    for r, tool in enumerate(TOOLS):
        data = load_tool(tool)
        touching, points, family = data["touching"], data["contact_cm"], data["family"]
        for c, fam in enumerate(("RTG", "LyGra")):
            ax, f = axes[r, c], family == fam
            for cls, color in CLASS_COLOR.items():
                cols = [i for i, name in enumerate(PART_NAMES) if part_class(name) == cls]
                pts = points[f][:, cols][touching[f][:, cols]]
                if len(pts) > MAX_POINTS:
                    pts = pts[np.random.default_rng(0).choice(len(pts), MAX_POINTS, replace=False)]
                angle = np.degrees(np.arctan2(pts[:, 2], pts[:, 1]))
                ax.scatter(pts[:, 0], angle, s=3, alpha=0.35, color=color, lw=0, label=cls, rasterized=True)
            ax.set_title(title(tool, fam, touching[f], data["strength"][f]), fontsize=9, loc="left", color=INK)
            ax.set_ylim(-180, 180)
            ax.set_yticks([-180, -90, 0, 90, 180])
            ax.grid(color=GRID, lw=0.6)
            if c == 0:
                ax.set_ylabel("angle around the tool axis (deg)")
            if r == 1:
                ax.set_xlabel("position along the tool axis (cm)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=color, label=cls) for cls, color in CLASS_COLOR.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Where each hand part touches the tool (contact within 3 mm), on the unrolled tool surface", color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(OUT, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
