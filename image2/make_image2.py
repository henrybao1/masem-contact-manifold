"""Figure 2: how many fingers take part in each grasp?

The contact MDS plane of Figure 1, coloured by the number of fingertips (distal segments) touching the tool.
Human grasps are the large outlined points, LyGra grasps the small dots.

    python -m image2.make_image2
"""
from __future__ import annotations

from pathlib import Path

from common.compute import load_tool
from common.config import TOOLS
from common.hand import DISTAL
from common.style import plt

OUT = Path(__file__).resolve().parent / "image2.png"


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    cmap = plt.get_cmap("viridis", 6)
    for ax, tool in zip(axes, TOOLS):
        data = load_tool(tool)
        xy, family = data["mds"], data["family"]
        closed = data["touching"][:, DISTAL].sum(1)
        lygra, human = family == "LyGra", family == "RTG"
        sc = ax.scatter(xy[lygra, 0], xy[lygra, 1], c=closed[lygra], cmap=cmap, vmin=-0.5, vmax=5.5, s=3, lw=0,
                        rasterized=True)
        ax.scatter(xy[human, 0], xy[human, 1], c=closed[human], cmap=cmap, vmin=-0.5, vmax=5.5, s=14,
                   edgecolors="#1A1A1A", lw=0.4, rasterized=True)
        ax.set_title(f"{tool}: contact map; outlined = human grasps ({int(human.sum())}), "
                     f"dots = LyGra ({int(lygra.sum())})", fontsize=9, loc="left")
        ax.set_xlabel("contact MDS 1 (cm)")
        ax.set_ylabel("contact MDS 2 (cm)")
        ax.set_aspect("equal", adjustable="datalim")
    colorbar = fig.colorbar(sc, ax=axes.tolist(), fraction=0.02, pad=0.01, ticks=range(6))
    colorbar.set_label("fingertips touching the tool (distal segments, of 5)")
    fig.suptitle("Contact space coloured by fingertip closure", fontsize=11)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
