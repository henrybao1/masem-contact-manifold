"""Compute what the four figures plot, once per tool, and cache it in cache/<tool>.npz.

    python -m common.compute --data-root DIR [--workers N]

Cached arrays per tool (n distinct grasps, 11 contact parts):
    family        (n,)        "LyGra" or "RTG"
    touching      (n, 11)     contact flags (closest collision sphere within 3 mm of the tool)
    contact_cm    (n, 11, 3)  contact points in the tool frame (cm)
    strength      (n, 14)     hold strength per gravity direction, in multiples of the tool's weight
    modes         (n,)        contact mode id (which parts touch)
    wrist_plane   (n, 2)      wrist pose on its first two principal axes
    w_hand_points (n,)        MASEM sampling probabilities in hand-point distance
    w_contact     (n,)        MASEM sampling probabilities in contact distance
    contact_knn   (n, 20)     indices of the 20 nearest grasps in contact distance
    mds           (n, 2)      classical MDS of the contact distance (cm)
    mds_share     (2,)        each MDS axis's share of the trace
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np

from .banks import load_grasps
from .config import CONTACT_M, GRAVITY, SPHERES, TOOL_SPECS, TOOLS, URDF, K
from .hand import HandFK, Surface, hand_contacts, load_spheres
from .hold import hold_strengths
from .metrics import (
    contact_knn,
    contact_mds,
    hand_point_features,
    knn,
    masem_weights,
    pca_project,
    wrist_features,
)

log = logging.getLogger(__name__)
CACHE = Path(__file__).resolve().parents[1] / "cache"


def compute_tool(data_root: Path, tool: str, workers: int) -> dict[str, np.ndarray]:
    """Contacts, hold strength, contact modes, MASEM weights and 2-D projections of one tool's distinct grasps."""
    spec = TOOL_SPECS[tool]
    grasps = load_grasps(data_root, tool)
    fk = HandFK(data_root / URDF, grasps.joint_names)
    gap, points, normals = hand_contacts(fk, load_spheres(data_root / SPHERES), Surface(data_root / spec.mesh),
                                         grasps.T, grasps.q)
    touching = gap <= CONTACT_M
    log.info("%s: %d distinct grasps, contacts done; hold test running", tool, len(touching))
    strength = hold_strengths(points, normals, touching, np.array(spec.com), GRAVITY * spec.mass_kg, workers)
    contact_cm = 100.0 * points
    bits = (touching * (1 << np.arange(touching.shape[1]))).sum(1)
    modes = np.unique(bits, return_inverse=True)[1]
    D_hand, _ = knn(hand_point_features(grasps.hand_points), K)
    D_contact, I_contact = contact_knn(contact_cm, touching, contact_cm, touching, K,
                                       self_index=np.arange(len(touching)))
    mds, mds_share = contact_mds(contact_cm, touching)
    log.info("%s: %d contact modes, MDS axis shares %.2f %.2f", tool, modes.max() + 1, *mds_share)
    return {"family": grasps.family, "touching": touching, "contact_cm": contact_cm, "strength": strength,
            "modes": modes, "wrist_plane": pca_project(wrist_features(grasps.T)),
            "w_hand_points": masem_weights(D_hand[:, -1]), "w_contact": masem_weights(D_contact[:, -1]),
            "contact_knn": I_contact, "mds": mds, "mds_share": mds_share}


def load_tool(tool: str, cache: Path = CACHE) -> dict[str, np.ndarray]:
    """The cached arrays of one tool (run common.compute first)."""
    path = cache / f"{tool}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run python -m common.compute --data-root DIR first")
    return dict(np.load(path, allow_pickle=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, required=True, help="folder that holds the inputs (see AGENTS.md)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.cache.mkdir(parents=True, exist_ok=True)
    for tool in TOOLS:   # hammer first: eigsh draws its start vector from a per-process random state
        np.savez_compressed(args.cache / f"{tool}.npz", **compute_tool(args.data_root, tool, args.workers))
        log.info("%s cached in %s", tool, args.cache / f"{tool}.npz")


if __name__ == "__main__":
    main()
