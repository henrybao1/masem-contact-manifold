"""Figure 1: how is the grasp space structured?

Rows hammer and glue. Columns: the wrist-pose PCA plane coloured by MASEM weights in hand-point distance, the same
plane coloured by MASEM weights in contact distance, and the contact MDS plane coloured by the contact weights.
Colour = MASEM weight x N, on one scale per row.

    python -m image1.make_image1
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common.compute import load_tool
from common.config import TOOLS
from common.style import plt

OUT = Path(__file__).resolve().parent / "image1.png"


def human_share(w: np.ndarray, family: np.ndarray) -> str:
    return f"human {100 * w[family == 'RTG'].sum():.1f}%"


def main() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.6))
    for r, tool in enumerate(TOOLS):
        data = load_tool(tool)
        family = data["family"]
        n = len(family)
        w_hand, w_contact = data["w_hand_points"], data["w_contact"]
        both = np.concatenate([w_hand, w_contact]) * n
        lo, hi = np.percentile(both, 2), np.percentile(both, 98)
        share = data["mds_share"]
        panels = [(data["wrist_plane"], w_hand, "wrist-pose PCA plane, MASEM on hand points (the original figure)"),
                  (data["wrist_plane"], w_contact, "same plane, MASEM on contact distance"),
                  (data["mds"], w_contact, (f"contact map (MDS, axes {100 * share[0]:.0f}% + "
                                            f"{100 * share[1]:.0f}%), MASEM on contact distance"))]
        for c, (xy, w, title) in enumerate(panels):
            ax = axes[r, c]
            sc = ax.scatter(xy[:, 0], xy[:, 1], c=w * n, s=3, cmap="viridis", lw=0, vmin=lo, vmax=hi, rasterized=True)
            ax.set_title(f"{tool}: {title}\nuniform over distinct grasps {human_share(np.full(n, 1 / n), family)} -> "
                         f"MASEM {human_share(w, family)}", fontsize=9, loc="left")
            ax.set_aspect("equal", adjustable="datalim")
            if c == 2:
                ax.set_xlabel("contact MDS 1 (cm)")
                ax.set_ylabel("contact MDS 2 (cm)")
            else:
                ax.set_xlabel("wrist PC1")
                ax.set_ylabel("wrist PC2")
        fig.colorbar(sc, ax=axes[r, :].tolist(), fraction=0.015, pad=0.01,
                     label="MASEM weight x N (1 = kept as is, >1 = under-sampled)")
    fig.suptitle("MASEM reweighting (k 20, tau 0.3) on distinct grasps: wrist-pose ring vs contact space", fontsize=11)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
