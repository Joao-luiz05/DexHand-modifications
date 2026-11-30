# DexHand V1 — Workspace analysis in MuJoCo

Script used in the undergraduate thesis *A study of biomimicry applied to robotic hands*
(Universidade de Brasília) to measure the reachable workspace of the
[DexHand V1](https://github.com/TheRobotStudio/V1.0-Dexhand) in simulation and to render
its motions (Chapter 4, *Workspace envelope analysis*).

| Command | Purpose |
|---|---|
| `workspace.py volume` | Samples the joints of each digit and measures the volume of the space reached by its fingertip pad, for each digit, for all digits together, for the thumb together with each finger (shared workspace) and for the whole hand with the wrist moving. |
| `workspace.py post` | Recomputes the shared workspaces and the point-cloud projections from the saved points, without sampling again. |
| `workspace.py ghosts` | Renders each motion with one opaque pose and two transparent "ghost" poses. |
| `workspace.py compose` | Combines several renders side by side, labelled (a), (b), (c)... |

## Requirements

- Python 3.9 or newer
- MuJoCo 3.1.6 or newer (the script uses `mj_geomDistance`); the results in the thesis were obtained with MuJoCo `<version>`
- NumPy
- SciPy (gap filling and convex hulls — without it, volumes are underestimated)
- Matplotlib (projections)
- Pillow (renders)

```
pip install -r requirements.txt
```

## The model

The script uses the fingertip pads as reference points. These are sites written by the
Kapandji target script, so the model with the targets must be generated first. Write it
**next to `DexHand.xml`**, so that the meshes in `assets/` are found:

```
cd "MuJoCo/Kapandji tests"
python kapandji_targets.py ../DexHand_model/mjcf/DexHand.xml -o ../DexHand_model/mjcf/DexHand_kapandji.xml
```

Reference points: `thumb_pad` for the thumb and `kapandji_3` to `kapandji_6` for the index,
middle, ring and little fingers — the pads of the distal phalanges, the same points that
touch in the Kapandji test. If the model lacks these sites, the script stops and says so.

The model must also have self-collision enabled with the contact exclusions described in the
thesis (`DexHand.xml` in this repository already has them), since poses in which links
interpenetrate are discarded.

## Workflow

All commands are run from this folder (`MuJoCo/Workspace tests`).

### 1. Volumes

```
python workspace.py volume ../DexHand_model/mjcf/DexHand_kapandji.xml --plot
```

For each digit, its actuators are sampled uniformly at random within their control ranges
(fingers: yaw, MCP flexion and coupled PIP–DIP flexion; thumb: yaw, roll, pitch and distal
flexion). The joint couplings are applied, the other digits stay in the `home` pose and the
wrist is neutral, and poses in which any two links interpenetrate by more than 0.5 mm are
discarded. The positions of the pad are recorded in a hand frame defined in the `home` pose:

- origin at the MCP joint of the middle finger
- *x* along the middle finger, pointing distally
- *z* in the palmar direction
- *y* = *z* × *x*, pointing towards the little finger

**Volume.** Space is divided into cubes of 2 mm, and the volume is the total volume of the
cubes reached by the pad, after a one-voxel morphological closing that fills the gaps left
between samples. The convex-hull volume is also reported; it overestimates, since it fills
in every concave region.

**Shared workspace.** Voxels reached by both the thumb pad and the pad of a finger, with the
wrist neutral: the region where the two can meet, as in a pinch. Collisions between the thumb
and the finger at those points are not checked, so it is an upper bound.

**Whole hand.** The digit workspaces are carried rigidly through a grid of wrist poses, with a
step chosen so that the fingertips move by about one voxel between neighbouring poses
(0.47°, 13 803 poses). Only the two wrist motions of the physical hand are used
(`Wrist_lower_pitch`, `Wrist_upper_yaw`); the model's additional joint between the wrist and
the palm (`Wrist_upper_pitch_3`) is kept neutral. Collisions between the digits and the
forearm are not checked during this sweep.

**Convergence.** Each row also gives the volume obtained with half of the samples. In the
thesis run, all digits changed by less than 3%: the volumes are lower bounds converged to
within about 3%. With the default seed, repeated runs on the same machine give identical
results. On a different platform the volumes may differ very slightly, because poses at the
edge of the interpenetration tolerance can be accepted or rejected differently: a run on
Linux with MuJoCo 4.0.1 matched the thesis values to within 0.3%.

Outputs, in `workspace/`:

- `workspace_volumes.csv` — volumes (cm³), half-sample volumes, raw voxel volumes, convex hulls, extents, valid poses
- `workspace_points.npz` — the pad positions of each digit (mm, hand frame)
- `workspace_projections.pdf` and `.png` — three orthogonal projections (with `--plot`)

| Option | Default | Meaning |
|---|---|---|
| `--samples` | 200 000 | poses per finger |
| `--thumb-samples` | 1 600 000 | poses for the thumb (four actuators) |
| `--voxel` | 2.0 | voxel edge (mm) |
| `--pen-tol` | 0.0005 | largest interpenetration accepted (m) |
| `--wrist` | the two wrist actuators | wrist actuators swept for the whole-hand row |
| `--no-wrist` | — | skip the whole-hand row |
| `--seed` | 0 | random seed |
| `--plot` | — | save the projections |
| `--out` | `workspace` | output folder |

The defaults reproduce the thesis results; the run takes roughly half an hour.

### 2. Shared workspaces and projections from saved points

```
python workspace.py post workspace/workspace_points.npz --plot
```

Takes a few seconds; writes `workspace_shared.csv` and the projections.

### 3. Ghost renders

```
python workspace.py ghosts ../DexHand_model/mjcf/DexHand_kapandji.xml
```

| Figure | View | Opaque pose | Faintest ghost | Intermediate ghost |
|---|---|---|---|---|
| `ghost_finger_flexion` | side | fingers extended | 50% flexion | 100% flexion |
| `ghost_finger_yaw` | palmar | finger yaw at maximum | neutral | finger yaw at minimum |
| `ghost_wrist_pitch` | side | wrist pitch at upper limit | neutral | wrist pitch at lower limit |
| `ghost_wrist_yaw` | palmar | wrist yaw at upper limit | neutral | wrist yaw at lower limit |
| `ghost_thumb` | palmar | thumb yaw at upper and pitch at lower limit | neutral | the opposite limits |

Each pose is rendered separately as a solid image, and the images are blended using their
depth maps, so that each ghost is a uniformly transparent copy of the whole hand (its inner
parts do not show through) and the opaque pose hides the ghosts behind it.

| Option | Default | Meaning |
|---|---|---|
| `--alphas REF NEUTRAL OTHER` | 1.0 0.2 0.5 | opacities of the reference, neutral and opposite poses |
| `--figures` | all | subset of the figures above |
| `--view` | per figure | `palm`, `side`, `back` or `top` |
| `--distance` | 0.45 | camera distance (m) |
| `--width`, `--height` | 1600, 1200 | image size (px) |
| `--floor` | — | show the floor (hidden by default, black background) |
| `--poses` | — | JSON file with custom figures, angles in degrees |
| `--out` | `workspace` | output folder |

Custom figures:

```json
{"index_curl": {"view": "side", "layers": [
  {"pose": {}, "alpha": 1.0},
  {"pose": {"Index_pitch_act": -40, "Index_tip_act": -40}, "alpha": 0.2},
  {"pose": {"Index_pitch_act": -80, "Index_tip_act": -80}, "alpha": 0.5}]}}
```

Headless Linux: set `MUJOCO_GL=egl` (or `osmesa`) before running.

### 4. Combined figure

The thesis figure combines three renders:

```
python workspace.py compose workspace/ghost_finger_flexion.png workspace/ghost_wrist_pitch.png workspace/ghost_wrist_yaw.png -o workspace/workspace_ghosts.pdf
```

The empty margins are cropped (`--pad`, default 30 px), the panels are scaled to the same height
and separated by white gaps (`--gap`, default 20 px), and labelled (a), (b), (c)
(`--no-labels` to omit).

## Results (thesis)

| Set | Volume (cm³) | Convex hull (cm³) | Extent *x*, *y*, *z* (mm) |
|---|---|---|---|
| Thumb | 1198.4 | 2059.5 | 137, 227, 203 |
| Index finger | 173.3 | 322.6 | 116, 79, 119 |
| Middle finger | 157.3 | 319.1 | 127, 72, 116 |
| Ring finger | 124.4 | 259.6 | 121, 66, 111 |
| Little finger | 114.9 | 212.8 | 109, 74, 101 |
| All digits, wrist neutral | 1536.7 | 3198.3 | 193, 227, 203 |
| All digits, with wrist motion | 10 826.3 | 13 509.9 | 246, 315, 322 |
| Thumb and index finger (shared) | 58.5 | — | 72, 50, 68 |
| Thumb and middle finger (shared) | 39.4 | — | 72, 34, 68 |
| Thumb and ring finger (shared) | 33.2 | — | 68, 32, 66 |
| Thumb and little finger (shared) | 32.7 | — | 70, 38, 60 |

## Limitations

- The model is ideal: no tendon slack, friction or printing tolerances, and its joint limits
  are those of the mechanism (set from sw2robot's joint sweep so that no parts collide), not the
  ranges of the current servos and firmware. Results are an upper bound on the performance of
  the physical hand.
- Volumes from sampling are lower bounds (converged to within about 3%); the gap filling also
  closes real gaps narrower than about 4 mm.
- Shared workspaces do not check thumb–finger collisions, and the whole-hand sweep does not
  check digit–forearm collisions.
- Contacts are computed on the convex hulls of the collision meshes, and the excluded body
  pairs can interpenetrate.

## License

- Code employed for the workspace evaluation was authored by the thesis author, João Luiz Machado Junior, and is freely distributed under the [MIT license](https://opensource.org/license/mit)

- The DexHand design is the result of a project authored by [The Robot Studios](https://github.com/TheRobotStudio/V1.0-Dexhand), being licensed by its authors under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
