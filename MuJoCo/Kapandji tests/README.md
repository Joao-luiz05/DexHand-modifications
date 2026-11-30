# DexHand V1 — Kapandji test in MuJoCo

Scripts used in the undergraduate thesis *A study of biomimicry applied to robotic hands*
(Universidade de Brasília) to evaluate thumb opposition of the
[DexHand V1](https://github.com/TheRobotStudio/V1.0-Dexhand) in simulation, using the
Kapandji test (Kapandji, 1986).

| Script | Purpose |
|---|---|
| `check_contacts.py` | Finds body pairs whose collision hulls overlap at rest or in almost every pose, so that they can be excluded from contact detection after self-collision is enabled. |
| `kapandji_targets.py` | Places the ten Kapandji target points on the model, on the collision surfaces, and writes a new model with them. |
| `kapandji_manual.py` | Opens the MuJoCo viewer; you pose the hand with the actuator sliders, and the script detects, records and renders every target the thumb reaches. |

## Requirements

- Python 3.9 or newer
- MuJoCo 3.1.6 or newer (the scripts use `mj_geomDistance`); the results in the thesis were obtained with MuJoCo `<version>`
- NumPy
- Pillow (only for the renders)

```
pip install -r requirements.txt
```

On macOS, run `kapandji_manual.py` with `mjpython` instead of `python`.

## The model

The scripts expect the MJCF model of the DexHand used in the thesis (`DexHand.xml`, with its
meshes in `assets/`). They rely on its names:

- bodies `Index_plp`, `Index_mlp`, `{Index,Middle,Ring,Pinky,Thumb}_tip`, `Pinky_mlp`, `Pinky_plp`, `Pinky_bulk`
- joints `{Index,Middle,Ring,Pinky}_pitch` (MCP flexion), `*_knuckle` (PIP), `*_tip` (DIP), `thumb_pitch`, `Thumb_knuckle`, `Thumb_tip`
- keyframe 0 (`home`): every finger extended
- flexion is the **negative** direction of the flexion joints

How the model was built (SolidWorks assembly → sw2robot and SolidWorks to URDF Exporter →
merged MJCF) and corrected (joint reference angles, self-collision, contact exclusions,
thumb-roll actuator gain) is described in Chapter 4 of the thesis.

## Workflow

All commands are run from this folder (`MuJoCo/Kapandji tests`). The model with the targets
must be written **next to `DexHand.xml`**, in `../DexHand_model/mjcf/`, so that it finds the
meshes in `assets/`.

### 1. Check self-collision

```
python check_contacts.py ../DexHand_model/mjcf/DexHand.xml
```

Lists the contacts present in the `home` pose and the body pairs in contact in more than 90%
of 1000 random poses, and prints suggested `<exclude body1=... body2=.../>` lines. Review
them, add the ones you accept to the `<contact>` section of the model, and run the script
again: the rest pose should report **0 self-contact pairs**.

### 2. Place the Kapandji targets

```
python kapandji_targets.py ../DexHand_model/mjcf/DexHand.xml -o ../DexHand_model/mjcf/DexHand_kapandji.xml
```

| Target | Landmark | Placement on the DexHand |
|---|---|---|
| 1 | Radial side, proximal phalanx of the index | radial face, at mid-length |
| 2 | Radial side, middle phalanx of the index | radial face, at mid-length |
| 3–6 | Tips of the index, middle, ring and little fingers | palmar face of the distal phalanx, at 75% of its length, centered across its width |
| 7 | DIP crease of the little finger | palmar face of the distal phalanx, at 10% of its length |
| 8 | PIP crease of the little finger | palmar face of the middle phalanx, at 15% of its length |
| 9 | MCP crease of the little finger | palmar face of the proximal phalanx, at 25% of its length |
| 10 | Distal palmar crease | palmar face of the little finger's palm segment, 8 mm proximal to the MCP joint |

Each target is projected onto the convex hull of the collision mesh, which is the surface
MuJoCo uses for contacts. The script first prints a sanity check of the palmar directions
(all angles should be close to 0°). Check the targets in the viewer by enabling site group 5
(Shift+5). Options: `--site-size` (visual radius of the targets, default 2.5 mm), `--debug`
(adds blue sites along each projection ray, in group 4).

### 3. Run the test

```
python kapandji_manual.py ../DexHand_model/mjcf/DexHand_kapandji.xml
```

Pose the hand with the sliders of the **Control** panel. A target turns green when the thumb's
distal phalanx comes within 2 mm of it; if the contact is held for 0.5 s, the script records
the distance, the face of the thumb that faces the target (tip, pad, side or back — the back is
reported but not counted), the actuator commands and a render of the current view. Keys:
**F5** records again the targets currently in contact, **F6** prints the status of all targets.
When the viewer is closed, the results and the score are printed and saved to
`kapandji_manual/kapandji_manual.json` and `.csv`.

| Option | Default | Meaning |
|---|---|---|
| `--tol` | 0.002 | contact distance (m) |
| `--hold` | 0.5 | time a contact must be held before it is recorded (s) |
| `--max-angle` | 120 | limit between the side and the back of the thumb (deg) |
| `--out` | `kapandji_manual` | output folder |
| `--no-render` | — | record poses without renders |
| `--render-saved` | — | re-render the poses saved in the output folder, without the viewer |

Protocol: following Kapandji's original description, the finger that is touched may flex to
meet the thumb; the wrist stays neutral and the other fingers stay extended.

## Limitations

- The model is ideal: no tendon slack, friction or printing tolerances. Results are an upper
  bound on the performance of the physical hand.
- Contacts are computed on the convex hulls of the collision meshes, and the excluded body
  pairs can interpenetrate.

## License

- Code employed for the Kapandji evaluation was authored by the thesis author, João Luiz Machado Junior, and is freely distributed under the [MIT license](https://opensource.org/license/mit)
   
- The DexHand design is the result of a project authored by [The Robot Studios](https://github.com/TheRobotStudio/V1.0-Dexhand), being licensed by its authors under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
