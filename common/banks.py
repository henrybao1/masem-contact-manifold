"""Grasp banks: the distinct grasps of each tool and their family (LyGra or human RTG)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import TOOL_SPECS, BankSpec


@dataclass(frozen=True)
class Grasps:
    """Distinct grasps of one tool, in bank order."""

    T: np.ndarray              # (n, 4, 4) hand root pose in the tool frame
    q: np.ndarray              # (n, 12) joint angles, in joint_names order
    hand_points: np.ndarray    # (n, 35, 3) hand points in the tool frame (m)
    family: np.ndarray         # (n,) "LyGra" or "RTG"
    joint_names: tuple[str, ...]


def _family(bank: np.lib.npyio.NpzFile, spec: BankSpec) -> np.ndarray:
    if spec.family is not None:
        return np.full(len(bank["qpos"]), spec.family)
    return np.where(bank["part"] == "rtg5k", "RTG", "LyGra")


def load_grasps(data_root: Path, tool: str) -> Grasps:
    """The tool's banks concatenated, keeping the first row of each distinct (pose, joints) pair."""
    specs = TOOL_SPECS[tool].banks
    banks = [np.load(data_root / spec.path, allow_pickle=False) for spec in specs]
    names = {tuple(str(j) for j in bank["joint_names"]) for bank in banks}
    if len(names) != 1:
        raise ValueError(f"{tool}: the banks disagree on the joint order")
    T = np.concatenate([bank["T_obj_hand"] for bank in banks]).astype(float)
    q = np.concatenate([bank["qpos"] for bank in banks]).astype(float)
    points = np.concatenate([bank["hand_points_obj"] for bank in banks]).astype(float)
    family = np.concatenate([_family(bank, spec) for bank, spec in zip(banks, specs)])
    key = np.round(np.concatenate([T.reshape(len(T), -1), q], 1), 5)
    first = np.sort(np.unique(key, axis=0, return_index=True)[1])
    return Grasps(T=T[first], q=q[first], hand_points=points[first], family=family[first], joint_names=names.pop())
