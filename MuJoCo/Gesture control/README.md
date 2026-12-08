# DexHand V1 — Gesture control in MuJoCo

Program that moves the MuJoCo model of the
[DexHand V1](https://github.com/TheRobotStudio/V1.0-Dexhand) with the user's own hand: a webcam
image is processed by MediaPipe's hand landmarker, the landmarks are converted into human joint
angles, and these are mapped onto the actuators of the model, which is simulated and drawn in
real time. It complements the undergraduate thesis *A study of biomimicry applied to robotic
hands* (Universidade de Brasília) as a supplementary tool, and is a simplified, single-program
version of the webcam-to-MuJoCo pipeline behind the real-time teleoperation architecture outlined
in Chapter 5.

| Script | Purpose |
|---|---|
| `gesture_hand.py` | The program: webcam and MediaPipe, retargeting, physics and viewer in one loop. |
| `angles.py` | Palm frame and human joint angles (MCP, PIP, DIP, lateral angle; thumb CMC, MCP and IP) from MediaPipe world landmarks. |
| `mapper.py` | Joint angles → the 19 actuator targets of the model; tuning knobs (`Tuning`) and per-user calibration (`Calibration`). |
| `retarget.py` | Robot reference measured from the model by forward kinematics, thumb pose table, One Euro filter (Casiez et al., 2012), and the `Retargeter` that chains everything. |
| `synthetic.py` | Animated synthetic hand, to try the program without a webcam. |

## Requirements

- Python 3.9 or newer (3.11 or 3.12 recommended: MediaPipe releases can lag the newest Python)
- MuJoCo 3.1.6 or newer; the program was tested with MuJoCo 4.1.0
- MediaPipe 0.10 or newer
- OpenCV (`opencv-python`)
- NumPy
- A webcam

```
pip install -r requirements.txt
```

On the first run, MediaPipe's hand landmarker model (`hand_landmarker.task`, about 8 MB) is
downloaded into `models/`.

On macOS, run the program with `mjpython` instead of `python`.

## The model

The program loads `../DexHand_model/mjcf/DexHand.xml` by default (another file can be given with
`--model`). It relies on the names of the model:

- actuators `{Index,Middle,Ring,Pinky}_{yaw,pitch,tip}_act`, `thumb_{yaw,roll,pitch}_act`,
  `Thumb_tip_act`; the wrist actuators are held at zero
- bodies `Wrist_upper`, `{Index,Middle,Ring,Pinky}_knuckle_1`, `*_plp`, `*_mlp`, `*_tip`,
  `cmc_b`, `Thumb_plp`, `Thumb_mlp`, `Thumb_tip`
- joints `thumb_yaw`, `thumb_roll`, `thumb_pitch`
- keyframe `home`: every joint at zero, every finger extended

Nothing else about the robot is typed into the code: the rest bend of each finger, the palm
frame and the thumb workspace are measured from the model by forward kinematics when it is
loaded, so the mapping follows the model if the XML is edited.

## Usage

All commands are run from this folder (`MuJoCo/Gesture control`).

```
python gesture_hand.py --simulate     # animated synthetic hand, no webcam needed
python gesture_hand.py                # webcam 0, right hand
python gesture_hand.py --hand left    # if the left hand is shown (the model is a right hand)
python gesture_hand.py --camera 1     # another webcam
```

Two windows open: the webcam image, with the 21 landmarks drawn as a skeleton (one color per
digit), and the MuJoCo viewer with the hand. The keys work in the **webcam window**:

| Key | Action |
|---|---|
| `q` / `Esc` | quit (closing the MuJoCo window also quits) |
| `c` | calibrate the open hand: hand flat, fingers fully extended, held still for about 1.5 s |
| `v` | calibrate the half-closed hand: fingers curled about half way (not a fist), held still for about 1.5 s |
| `x` | clear the calibration |
| `r` | return the hand to its rest pose |

The calibration is saved to `calibration.json` and loaded at the next start. It should be
repeated when the camera position or the lighting changes.

| Option | Default | Meaning |
|---|---|---|
| `--camera` | 0 | webcam index |
| `--hand` | `right` | hand shown to the camera (`right` or `left`) |
| `--width`, `--height` | 640, 480 | requested webcam resolution |
| `--confidence` | 0.5 | MediaPipe detection and tracking confidence |
| `--model` | `../DexHand_model/mjcf/DexHand.xml` | MJCF model |
| `--calibration` | `calibration.json` | calibration file |
| `--simulate` | — | synthetic hand instead of the webcam |

## How it works

1. **Landmarks.** MediaPipe returns 21 *world* landmarks (metric, centered on the hand), so the
   joint angles do not depend on where the hand is in the image.
2. **Joint angles** (`angles.py`). A palm frame is built from the wrist and the index, middle and
   little finger MCP landmarks. For each finger, the MCP, PIP and DIP flexion and the lateral
   angle of the proximal phalanx are measured; for the thumb, the direction of the metacarpal,
   the bend of the proximal phalanx and the IP flexion.
3. **Mapping** (`mapper.py`):

   | Actuator | Source | Rule |
   |---|---|---|
   | `F_pitch_act` | MCP flexion | 1:1, sign inverted (flexion is negative in the model), plus the rest bend of the model |
   | `F_tip_act` | PIP and DIP flexion | the larger of the two: the model drives PIP and DIP with one coupled command |
   | `F_yaw_act` | lateral angle | 1:1, faded out as the finger flexes, when the lateral angle is poorly defined |
   | `thumb_{yaw,roll,pitch}_act` | thumb bone directions | nearest pose in a table of 10,469 poses built from the model at start-up |
   | `Thumb_tip_act` | IP flexion | half the IP flexion, since the command drives two coupled joints |
   | wrist | — | held at zero: hand landmarks carry no forearm reference |

4. **Filtering.** A One Euro filter smooths the targets, and every command changes by at most
   8 rad/s, so the hand does not jump when tracking resumes.
5. **Simulation.** After each webcam frame, the model is stepped (1 ms timestep) until simulation
   time matches the wall clock, so the hand moves at real speed. If the hand is lost, the last
   target is kept for 0.25 s, the pose is then held, and after 1.5 s the hand returns slowly to rest.

Self-collision is enabled in the model, so a target that would push one digit through another
is not reached: the actuator presses against the contact instead.

## Limitations

- Fingers are followed well; the thumb is approximate, since its joint layout differs from the
  human thumb and its pose is chosen from a table (steps of about 3 to 6 degrees).
- Each finger has one command for PIP and DIP, so independent DIP motion cannot be reproduced.
- The wrist is not tracked.
- Joint angles from a single camera are noisy, especially the lateral angles and poses in which
  fingers hide each other; the calibration and the dead bands in `mapper.Tuning` reduce this.
- Physics takes about 0.16 ms per 1 ms step with self-collision on, about 5 ms of simulation per
  webcam frame at 30 frames per second.
- The model is ideal: no tendon slack, friction or printing tolerances. The motion shown is an
  upper bound on what the physical hand can do.

## License

- Code employed for the gesture control was authored by the thesis author, João Luiz Machado Junior, and is freely distributed under the [MIT license](https://opensource.org/license/mit)

- The DexHand design is the result of a project authored by [The Robot Studios](https://github.com/TheRobotStudio/V1.0-Dexhand), being licensed by its authors under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- The hand landmarker model is downloaded from Google's MediaPipe and is not part of this repository.
