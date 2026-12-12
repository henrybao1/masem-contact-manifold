"""Constants and input locations shared by the four figures."""
from __future__ import annotations

from dataclasses import dataclass

TOOLS = ("hammer", "glue")
FAMILIES = ("LyGra", "RTG")  # RTG: human grasps retargeted to the XHand

# Contacts and the static hold test (heuristics of the published analysis).
CONTACT_M = 0.003       # a hand part touches when its closest collision sphere is within 3 mm of the tool surface
MU = 0.8                # friction coefficient of the hold test
PALM_CAP_N = 15.0       # normal-force cap of the palm (N)
SEGMENT_CAP_N = 7.5     # normal-force cap of each finger segment (N)
GRAVITY = 9.81          # m/s^2

# Contact distance and MASEM.
DELTA_CM = 2.0          # cost of making or breaking one contact (cm)
K = 20                  # MASEM neighbourhood size
TAU = 0.3               # MASEM exponent: sampling weight ~ (distance to the k-th neighbour) ** TAU

SURFACE_SAMPLES = 400_000   # area-weighted samples of the tool mesh
SURFACE_SEED = 0

# Robot inputs, relative to the data root.
URDF = "hammer-robust/assets/urdf/fr3_xhand_calibrated/fr3_xhand.urdf"
SPHERES = "masem_analysis/deep/data/fr3_xhand.yml"


@dataclass(frozen=True)
class BankSpec:
    """One grasp bank file and the family of its grasps."""

    path: str                 # relative to the data root
    family: str | None        # "LyGra" or "RTG"; None: read it from the bank's "part" field


@dataclass(frozen=True)
class ToolSpec:
    """The banks, surface and inertia of one tool."""

    banks: tuple[BankSpec, ...]
    mesh: str                 # tool surface mesh, relative to the data root
    mass_kg: float
    com: tuple[float, float, float]   # centre of mass in the tool frame (m)


TOOL_SPECS = {
    "hammer": ToolSpec(
        banks=(
            BankSpec("hammer_wrap_5090/drive_hammer_banks/grasp_bank_workpro_350g_lygra5000_xhand_effort_right.npz",
                     "LyGra"),
            BankSpec("hammer_wrap_5090/drive_hammer_banks/grasp_bank_workpro_350g_rtg5000_xhand_effort_right.npz",
                     "RTG"),
        ),
        mesh="hammer-robust/training_inputs/hammer/library/object/meshes/x10_workpro_hammer_visual.obj",
        mass_kg=0.35,
        com=(0.041908, 0.000269, 0.001999),
    ),
    "glue": ToolSpec(
        banks=(BankSpec("masem_analysis/banks/grasp_bank_rtg5k_lygrarand5k_xhand_effort_right.npz", None),),
        mesh="masem_analysis/banks/glue_meshes/glue_visual.obj",
        mass_kg=0.090293,
        com=(0.003964, 0.0, 0.0),
    ),
}
