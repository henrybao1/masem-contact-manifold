# AGENTS.md

Guide for agents and people working in this repository.

## What this is

Code for four figures that compare two grasp families of the FR3 + XHand, LyGra and human (RTG), on two tools:
a hammer and a glue bottle. The figures show the grasps in wrist-pose, hand-point and contact space, with MASEM
sampling weights (k 20, tau 0.3). `README.md` explains each figure and its measures (in Chinese).

## Layout

```
common/          shared code
  config.py      heuristics and input paths
  banks.py       distinct grasps of each tool and their family
  hand.py        XHand forward kinematics, collision spheres, tool surface, hand-tool contacts
  hold.py        static hold test: friction-cone LP over 14 gravity directions
  metrics.py     wrist, hand-point and contact distances, k-NN, MASEM weights, TwoNN, PCA, classical MDS
  compute.py     computes everything once per tool and caches it in cache/<tool>.npz
  style.py       matplotlib backend and style
image1/          make_image1.py -> image1.png   Figure 1: wrist-pose ring vs contact space, MASEM weights
image2/          make_image2.py -> image2.png   Figure 2: fingertips touching the tool
image3/          make_image3.py -> image3.png   Figure 3: contacts on the unrolled tool surface
image4/          make_image4.py -> image4.png   Figure 4: each family's contact manifold and five measures
```

## Commands

Run from the repository root with Python 3.11 or newer.

```bash
pip install -r requirements.txt
python -m common.compute --data-root /path/to/data
python -m image1.make_image1
```

`common.compute` writes `cache/hammer.npz` and `cache/glue.npz`; it took 4 minutes on an 8-core laptop, most of it
in the hold test. Each image script reads the cache and rewrites its PNG. `bash run_all.sh /path/to/data` runs all
five steps.

## Inputs

The inputs are not in git. `--data-root` points at a folder that holds them at these paths:

| Path under the data root | Content |
|---|---|
| `hammer_wrap_5090/drive_hammer_banks/grasp_bank_workpro_350g_lygra5000_xhand_effort_right.npz` | hammer, 5,000 LyGra grasps |
| `hammer_wrap_5090/drive_hammer_banks/grasp_bank_workpro_350g_rtg5000_xhand_effort_right.npz` | hammer, 5,000 human rows (107 distinct grasps) |
| `hammer-robust/training_inputs/hammer/library/object/meshes/x10_workpro_hammer_visual.obj` | hammer surface |
| `masem_analysis/banks/grasp_bank_rtg5k_lygrarand5k_xhand_effort_right.npz` | glue, 5,000 human and 5,000 LyGra grasps |
| `masem_analysis/banks/glue_meshes/glue_visual.obj` | glue surface |
| `hammer-robust/assets/urdf/fr3_xhand_calibrated/fr3_xhand.urdf` | FR3 + XHand URDF; only the hand's joint tree is read |
| `masem_analysis/deep/data/fr3_xhand.yml` | cuRobo collision spheres of the hand links |

A bank needs the fields `T_obj_hand`, `qpos`, `hand_points_obj` and `joint_names`; the glue bank's `part` field
gives each grasp's family. Paths, tool masses and centres of mass live in `common/config.py`.

## Invariants

- The PNGs in git are the published figures. A change meant to keep the analysis must reproduce them pixel for
  pixel: rerun `common.compute` and the four scripts, then compare against the committed PNGs. They were made with
  numpy 2.1, scipy 1.17 and matplotlib 3.10.
- The heuristics are constants in `common/config.py`: contact within 3 mm, friction 0.8, force caps of 15 N (palm)
  and 7.5 N (finger segment), contact make-or-break cost 2 cm, MASEM k 20 and tau 0.3. Changing one changes the
  figures and the numbers in `README.md`; update both together.
- MDS eigenvectors have arbitrary signs. `metrics.contact_mds` flips each axis to positive skew, which gives the
  published orientation. `README.md` describes positions in the plots ("upper left", "on the right"), so keep it.
- `common.compute` runs the hammer before the glue. `eigsh` draws its start vector from a per-process random state,
  so keep the order to reproduce the cache bit for bit.
- Distinct grasps: bank rows deduplicated on (pose, joint angles) rounded to 5 decimals, first row kept, bank order.

## Conventions

- Computation lives in `common/`; the image scripts only read the cache and plot.
- Type hints on every function, frozen dataclasses for configuration, `logging` rather than `print`.
- Keep files under 400 lines.
