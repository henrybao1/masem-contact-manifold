"""The XHand as contact parts: forward kinematics, collision spheres, the tool surface and hand-tool contacts."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml  # type: ignore[import-untyped]
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .config import SURFACE_SAMPLES, SURFACE_SEED

# The 11 contact parts: the palm and the proximal (_1) and distal (_2) segment of each finger, with their links.
PARTS: dict[str, tuple[str, ...]] = {
    "palm": ("right_hand_link", "right_hand_ee_link", "right_hand_back_link"),
    "thumb_1": ("right_hand_thumb_bend_link", "right_hand_thumb_rota_link1", "right_hand_thumb_rotaback_link1"),
    "thumb_2": ("right_hand_thumb_rota_link2", "right_hand_thumb_rotaback_link2", "right_hand_thumb_rota_tip"),
    "index_1": ("right_hand_index_bend_link", "right_hand_index_rota_link1", "right_hand_index_rotaback_link1"),
    "index_2": ("right_hand_index_rota_link2", "right_hand_index_rotaback_link2", "right_hand_index_rota_tip"),
    "middle_1": ("right_hand_mid_link1", "right_hand_midback_link1"),
    "middle_2": ("right_hand_mid_link2", "right_hand_midback_link2", "right_hand_mid_tip"),
    "ring_1": ("right_hand_ring_link1", "right_hand_ringback_link1"),
    "ring_2": ("right_hand_ring_link2", "right_hand_ringback_link2", "right_hand_ring_tip"),
    "pinky_1": ("right_hand_pinky_link1", "right_hand_pinkyback_link1"),
    "pinky_2": ("right_hand_pinky_link2", "right_hand_pinkyback_link2", "right_hand_pinky_tip"),
}
PART_NAMES = tuple(PARTS)
DISTAL = [i for i, name in enumerate(PART_NAMES) if name.endswith("_2")]   # the five fingertip segments


def _origin(element: ET.Element | None) -> np.ndarray:
    T = np.eye(4)
    if element is None:
        return T
    T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in element.get("rpy", "0 0 0").split()]).as_matrix()
    T[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
    return T


def _link(joint: ET.Element, tag: str) -> str:
    element = joint.find(tag)
    link = element.get("link") if element is not None else None
    if link is None:
        raise ValueError(f"URDF joint {joint.get('name')} has no {tag} link")
    return link


class HandFK:
    """Forward kinematics of the hand subtree below ``root`` of a URDF."""

    def __init__(self, urdf: Path, joint_names: tuple[str, ...], root: str = "right_hand_link"):
        self.children: dict[str, list[dict]] = {}
        for joint in ET.parse(urdf).getroot().findall("joint"):
            axis = joint.find("axis")
            self.children.setdefault(_link(joint, "parent"), []).append({
                "name": joint.get("name"), "type": joint.get("type"), "child": _link(joint, "child"),
                "origin": _origin(joint.find("origin")),
                "axis": np.array([float(v) for v in axis.get("xyz", "1 0 0").split()]) if axis is not None
                else np.zeros(3),
            })
        self.root = root
        self.index = {name: i for i, name in enumerate(joint_names)}

    def links(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """Joint angles (n, J) -> {link: (n, 4, 4) pose in the root frame}."""
        n = len(q)
        poses = {self.root: np.repeat(np.eye(4)[None], n, 0)}
        stack = [self.root]
        while stack:
            parent = stack.pop()
            for joint in self.children.get(parent, []):
                T = poses[parent] @ joint["origin"]
                if joint["type"] in ("revolute", "continuous"):
                    angle = q[:, self.index[joint["name"]]]
                    turn = np.repeat(np.eye(4)[None], n, 0)
                    turn[:, :3, :3] = Rotation.from_rotvec(angle[:, None] * joint["axis"][None]).as_matrix()
                    T = T @ turn
                poses[joint["child"]] = T
                stack.append(joint["child"])
        return poses


def load_spheres(yml: Path) -> dict[str, np.ndarray]:
    """cuRobo collision spheres (k, 4: centre xyz, radius) of every link of the contact parts."""
    data = yaml.safe_load(Path(yml).read_text())
    spheres = data.get("robot_cfg", data).get("kinematics", data).get("collision_spheres", None)
    if spheres is None:
        spheres = data["collision_spheres"]
    links = [link for part in PARTS.values() for link in part]
    return {link: np.array([[*s["center"], s["radius"]] for s in spheres[link]]) for link in links if link in spheres}


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of a Wavefront OBJ file (polygons fanned into triangles)."""
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(token.split("/")[0]) for token in line.split()[1:]]
            faces.extend([idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1))
    V, F = np.array(vertices), np.array(faces)
    return V, np.where(F < 0, F + len(V), F - 1)


class Surface:
    """Dense area-weighted samples of a mesh surface with outward normals, for nearest-surface queries."""

    def __init__(self, mesh: Path, n: int = SURFACE_SAMPLES, seed: int = SURFACE_SEED):
        V, F = load_obj(mesh)
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        cross = np.cross(b - a, c - a)
        area = 0.5 * np.linalg.norm(cross, axis=1)
        normal = cross / np.maximum(2 * area[:, None], 1e-12)
        rng = np.random.default_rng(seed)
        tri = rng.choice(len(F), n, p=area / area.sum())
        u, v = rng.random(n), rng.random(n)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        self.points = a[tri] + u[:, None] * (b[tri] - a[tri]) + v[:, None] * (c[tri] - a[tri])
        self.normals = normal[tri]
        if np.mean(((self.points - V.mean(0)) * self.normals).sum(1)) < 0:   # point away from the mesh centroid
            self.normals = -self.normals
        self.tree = cKDTree(self.points)

    def query(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Signed distance (outside positive), nearest surface point and outward normal for points x (..., 3)."""
        flat = x.reshape(-1, 3)
        d, i = self.tree.query(flat)
        sign = np.sign(((flat - self.points[i]) * self.normals[i]).sum(1))
        sign[sign == 0] = 1
        shape = x.shape[:-1]
        return (sign * d).reshape(shape), self.points[i].reshape(*shape, 3), self.normals[i].reshape(*shape, 3)


def hand_contacts(fk: HandFK, spheres: dict[str, np.ndarray], surface: Surface, T: np.ndarray,
                  q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per grasp and contact part: gap to the tool (m), contact point and inward normal, in the tool frame.

    The gap of a part is that of its closest collision sphere (signed centre distance minus radius).
    """
    poses = fk.links(q)
    n = len(q)
    gap = np.full((n, len(PARTS)), np.inf)
    point, normal = np.zeros((n, len(PARTS), 3)), np.zeros((n, len(PARTS), 3))
    rows = np.arange(n)
    for g, links in enumerate(PARTS.values()):
        centres, radii = [], []
        for link in links:
            sph = spheres.get(link)
            if sph is None:
                continue
            P = poses[link]
            centres.append(np.einsum("nij,kj->nki", P[:, :3, :3], sph[:, :3]) + P[:, None, :3, 3])
            radii.append(np.repeat(sph[None, :, 3], n, 0))
        if not centres:
            continue
        c = np.concatenate(centres, 1)
        c_tool = np.einsum("nij,nkj->nki", T[:, :3, :3], c) + T[:, None, :3, 3]
        signed, surface_point, surface_normal = surface.query(c_tool)
        sphere_gap = signed - np.concatenate(radii, 1)
        k = np.argmin(sphere_gap, axis=1)
        gap[:, g] = sphere_gap[rows, k]
        point[:, g] = surface_point[rows, k]
        normal[:, g] = -surface_normal[rows, k]   # the force on the tool points inward
    return gap, point, normal
