"""Grasp representations and distances, MASEM weights, intrinsic dimension and 2-D projections."""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from .config import DELTA_CM, TAU

BLOCK = 64   # rows per block of a dense distance computation


def wrist_features(T: np.ndarray) -> np.ndarray:
    """Wrist pose (n, 9): position in cm and the first two rotation columns scaled by 5."""
    return np.concatenate([100 * T[:, :3, 3], 5 * T[:, :3, 0], 5 * T[:, :3, 1]], 1)


def hand_point_features(points_m: np.ndarray) -> np.ndarray:
    """Hand points (n, K, 3) in metres -> (n, 3K) whose Euclidean distance is the RMS point distance in cm."""
    return (100.0 * points_m.reshape(len(points_m), -1)) / np.sqrt(points_m.shape[1])


def knn(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Euclidean k nearest neighbours, self excluded: distances (n, k) ascending and indices."""
    n, sq = len(X), (X ** 2).sum(1)
    D, I = np.empty((n, k)), np.empty((n, k), dtype=int)
    for s in range(0, n, 1024):
        e = min(n, s + 1024)
        d2 = np.maximum(sq[s:e, None] + sq[None, :] - 2 * X[s:e] @ X.T, 0.0)
        d2[np.arange(e - s), np.arange(s, e)] = np.inf
        idx = np.argpartition(d2, k, axis=1)[:, :k]
        dd = np.take_along_axis(d2, idx, 1)
        order = np.argsort(dd, 1)
        I[s:e], D[s:e] = np.take_along_axis(idx, order, 1), np.sqrt(np.take_along_axis(dd, order, 1))
    return D, I


def contact_d2(Pa: np.ndarray, Ma: np.ndarray, P: np.ndarray, M: np.ndarray, delta: float = DELTA_CM) -> np.ndarray:
    """Squared contact distance (cm^2) from grasps a to all grasps.

    Contact points P (n, parts, 3) in cm and touch flags M (n, parts). Per part: the squared distance between the two
    contact points when both grasps touch with it, delta^2 when exactly one does, 0 when neither; mean over parts.
    """
    both = Ma[:, None, :] & M[None, :, :]
    diff2 = ((Pa[:, None, :, :] - P[None, :, :, :]) ** 2).sum(-1)
    one = Ma[:, None, :] ^ M[None, :, :]
    return (np.where(both, diff2, 0.0).sum(-1) + delta ** 2 * one.sum(-1)) / M.shape[1]


def contact_knn(Pa: np.ndarray, Ma: np.ndarray, P: np.ndarray, M: np.ndarray, k: int,
                self_index: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Exact k nearest contact distances (cm, ascending) and indices from grasps a into all grasps.

    self_index[i] is grasp a_i's own row in (P, M), excluded from its neighbours.
    """
    n = len(Pa)
    D, I = np.empty((n, k)), np.empty((n, k), int)
    for s in range(0, n, BLOCK):
        e = min(n, s + BLOCK)
        d2 = contact_d2(Pa[s:e], Ma[s:e], P, M)
        if self_index is not None:
            d2[np.arange(e - s), self_index[s:e]] = np.inf
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        dd = np.take_along_axis(d2, idx, 1)
        order = np.argsort(dd, 1)
        I[s:e], D[s:e] = np.take_along_axis(idx, order, 1), np.sqrt(np.take_along_axis(dd, order, 1))
    return D, I


def masem_weights(eps_k: np.ndarray, tau: float = TAU) -> np.ndarray:
    """MASEM sampling probabilities: proportional to the distance to the k-th neighbour, to the power tau."""
    w = np.maximum(eps_k, 0.0) ** tau
    return w / w.sum()


def twonn(D: np.ndarray) -> float:
    """TwoNN intrinsic dimension from first- and second-neighbour distances (largest 10% of ratios dropped)."""
    ok = D[:, 0] > 1e-9
    mu = np.sort(D[ok, 1] / D[ok, 0])[: int(0.9 * ok.sum())]
    return float(len(mu) / np.log(mu).sum())


def pca_project(X: np.ndarray) -> np.ndarray:
    """Coordinates on the first two principal axes, in standard deviations."""
    mean = X.mean(0)
    _, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    return ((X - mean) @ Vt[:2].T) / (S[:2] / np.sqrt(len(X) - 1))


def contact_mds(P: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classical MDS of the contact distance: 2-D coordinates (n, 2) in cm and each axis's share of the trace.

    The double-centred squared-distance matrix is applied implicitly; its top two eigenvectors come from eigsh.
    Eigenvector signs are arbitrary, so each axis is flipped to positive skew (the orientation of the figures).
    """
    n = len(P)
    D2 = np.empty((n, n), np.float32)
    for s in range(0, n, BLOCK):
        D2[s:s + BLOCK] = contact_d2(P[s:s + BLOCK], M[s:s + BLOCK], P, M)

    def matvec(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, np.float64).ravel()
        y = (D2 @ (v - v.mean()).astype(np.float32)).astype(np.float64)
        return -0.5 * (y - y.mean())

    values, vectors = eigsh(LinearOperator((n, n), matvec=matvec, dtype=np.float64), k=2, which="LA")
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    coords = vectors * np.sqrt(values)
    centred = coords - coords.mean(0)
    coords *= np.where((centred ** 3).mean(0) < 0, -1.0, 1.0)
    trace = float(D2.sum(dtype=np.float64)) / (2 * n)
    return coords, values / trace
