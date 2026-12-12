"""Figure 4: how diverse is each grasp family?

The contact MDS plane of Figure 1 for each tool (rows) and family (columns). The family's grasps are coloured by
MASEM weights computed inside the family; the other family is grey. Titles give five measures per family:
contact modes, contact dimension (TwoNN), mean fingertips touching, the share that holds in all 14 gravity
directions, and the mixing index with the other family.

    python -m image4.make_image4
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common.compute import load_tool
from common.config import FAMILIES, TAU, TOOLS, K
from common.hand import DISTAL
from common.metrics import contact_knn, twonn
from common.style import plt

OUT = Path(__file__).resolve().parent / "image4.png"
NAME = {"LyGra": "LyGra", "RTG": "human (RTG)"}
GREY, INK = "#D4D4D4", "#1A1A1A"
SMALL_FAMILY = 500   # families smaller than this are drawn with large outlined points


def family_measures(data: dict[str, np.ndarray], fam: str) -> tuple[dict, np.ndarray]:
    """The five title measures of one family, and its in-family MASEM weight x N per grasp."""
    family, touching, points = data["family"], data["touching"], data["contact_cm"]
    f = np.flatnonzero(family == fam)
    k = min(K, len(f) - 1)
    D, _ = contact_knn(points[f], touching[f], points[f], touching[f], k, self_index=np.arange(len(f)))
    weight = D[:, -1] ** TAU
    weight /= weight.sum()
    other_share = (family[data["contact_knn"][f]] != fam).mean()      # among each grasp's 20 nearest in the bank
    expected = (len(family) - len(f)) / (len(family) - 1)               # the same share under random labels
    measures = {
        "modes": len(np.unique(data["modes"][f])),
        "dimension": round(twonn(D), 2),
        "fingertips": round(float(touching[f][:, DISTAL].sum(1).mean()), 2),
        "holds_all": round(float((data["strength"][f].min(1) >= 1).mean()), 3),
        "mixing": round(float(other_share / expected), 3),
    }
    return measures, weight * len(f)


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11))
    for r, tool in enumerate(TOOLS):
        data = load_tool(tool)
        xy = data["mds"]
        for c, fam in enumerate(FAMILIES):
            ax = axes[r, c]
            x, wn = family_measures(data, fam)
            f = np.flatnonzero(data["family"] == fam)
            rest = np.setdiff1d(np.arange(len(xy)), f)
            small = len(f) < SMALL_FAMILY
            ax.scatter(xy[rest, 0], xy[rest, 1], s=2, color=GREY, lw=0, rasterized=True)
            sc = ax.scatter(xy[f, 0], xy[f, 1], c=wn, s=16 if small else 3, cmap="viridis", lw=0.2 if small else 0,
                            edgecolors=INK if small else "none", vmin=np.percentile(wn, 2),
                            vmax=np.percentile(wn, 98), rasterized=True)
            fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02, label="MASEM weight x N inside the family")
            ax.set_title(f"{tool}, {NAME[fam]}: {len(f)} distinct grasps, {x['modes']} modes, "
                         f"contact dimension {x['dimension']:.1f}\nfingertips touching "
                         f"{x['fingertips']:.1f} of 5, holds all directions {100 * x['holds_all']:.0f}%, "
                         f"mixing with the other family {x['mixing']:.2f}", fontsize=9, loc="left")
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xlabel("contact MDS 1 (cm)")
            ax.set_ylabel("contact MDS 2 (cm)")
    fig.suptitle("Contact manifold of each family, on the tool's shared contact map (grey: the other family);\n"
                 "colour = MASEM weight (k 20, tau 0.3) computed inside the family", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
