"""Static hold test: the largest multiple of the tool's weight the contacts can hold, per gravity direction."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import linprog

from .config import MU, PALM_CAP_N, SEGMENT_CAP_N
from .hand import PART_NAMES

MAX_STRENGTH = 50.0   # the LP's bound on the weight multiple
CHUNK = 200           # grasps per worker job


def gravity_directions() -> np.ndarray:
    """14 directions: the 6 axes and the 8 cube diagonals."""
    axes = np.concatenate([np.eye(3), -np.eye(3)])
    diagonals = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / np.sqrt(3)
    return np.concatenate([axes, diagonals])


DIRECTIONS = gravity_directions()


def hold_strength(points: np.ndarray, normals: np.ndarray, caps: np.ndarray, com: np.ndarray, weight: float,
                  mu: float = MU, edges: int = 8) -> np.ndarray:
    """Largest weight multiple s per gravity direction, (len(DIRECTIONS),).

    Contact forces lie in pyramidal friction cones (``edges`` edges, coefficient ``mu``); the normal force of contact
    i is at most caps[i] newtons; force and torque about the centre of mass balance s * weight * direction.
    """
    m = len(points)
    if m == 0:
        return np.zeros(len(DIRECTIONS))
    generators = []
    for n_i in normals:
        a = np.cross(n_i, [1.0, 0, 0]) if abs(n_i[0]) < 0.9 else np.cross(n_i, [0, 1.0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(n_i, a)
        angle = 2 * np.pi * np.arange(edges) / edges
        generators.append(n_i[None] + mu * (np.cos(angle)[:, None] * a[None] + np.sin(angle)[:, None] * b[None]))
    G = np.concatenate(generators)                      # (m * edges, 3), unit normal component each
    owner = np.repeat(np.arange(m), edges)
    wrench = np.concatenate([G.T, np.cross(points[owner] - com, G).T])   # (6, m * edges)
    nv = wrench.shape[1]
    A_ub = np.zeros((m, nv + 1))
    A_ub[owner, np.arange(nv)] = 1.0                     # edge weights of a contact sum to its normal force
    cost = np.zeros(nv + 1)
    cost[-1] = -1.0
    out = np.zeros(len(DIRECTIONS))
    for k, direction in enumerate(DIRECTIONS):
        gravity = weight * np.concatenate([direction, np.zeros(3)])      # no torque about the centre of mass
        A_eq = np.concatenate([wrench, gravity[:, None]], 1)              # wrench @ lambda + s * gravity = 0
        res = linprog(cost, A_ub=A_ub, b_ub=caps, A_eq=A_eq, b_eq=np.zeros(6),
                      bounds=[(0, None)] * nv + [(0, MAX_STRENGTH)], method="highs")
        out[k] = res.x[-1] if res.status == 0 else 0.0
    return out


def _part_caps(parts: np.ndarray) -> np.ndarray:
    return np.array([PALM_CAP_N if PART_NAMES[p] == "palm" else SEGMENT_CAP_N for p in parts])


def _strength_chunk(job: tuple) -> np.ndarray:
    points, normals, touching, com, weight = job
    out = np.zeros((len(touching), len(DIRECTIONS)))
    for i, mask in enumerate(touching):
        parts = np.flatnonzero(mask)
        if len(parts) >= 2:   # a single contact cannot hold the tool
            out[i] = hold_strength(points[i][parts], normals[i][parts], _part_caps(parts), com, weight)
    return out


def hold_strengths(points: np.ndarray, normals: np.ndarray, touching: np.ndarray, com: np.ndarray, weight: float,
                   workers: int) -> np.ndarray:
    """Hold strength of every grasp in every direction, (n, 14), computed in parallel."""
    jobs = [(points[s:s + CHUNK], normals[s:s + CHUNK], touching[s:s + CHUNK], com, weight)
            for s in range(0, len(touching), CHUNK)]
    with ProcessPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(_strength_chunk, jobs)))
