# DexHand V1 — MuJoCo model

MJCF model of the DexHand V1 used in the thesis. It was generated from the SolidWorks assembly
in `SolidWorks/` (sw2robot and SolidWorks to URDF Exporter, merged into one MJCF) and then
corrected as described in Chapter 4 of the thesis.

    mjcf/DexHand.xml   the model
    mjcf/assets/       its mesh files (binary STL)

Load it with:

```python
import mujoco
model = mujoco.MjModel.from_xml_path("mjcf/DexHand.xml")
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)   # "home": every finger extended
```

or open it in the viewer with `python -m mujoco.viewer --mjcf=mjcf/DexHand.xml`.

## Contents

- 27 hinge joints and 19 position actuators: 3 for the wrist, 4 for the thumb (yaw, roll,
  pitch, tip) and 3 for each finger (yaw, pitch, tip)
- equality constraints that couple the PIP and DIP joints of the thumb and of each finger, as
  the tendons do in the physical hand, and the joints of the upper wrist
- the forearm is fixed in space (no free joint); gravity is on, timestep 1 ms
- self-collision enabled between the parts of the hand, with exclusions for neighbouring bodies
  whose collision hulls overlap at rest
- keyframe `home`, with every joint at zero

Some elements were created by the exporter and are not used in the thesis: the ground plane, the
small contact spheres at the fingertips (`*_tip_toe`) and the site `imu_in_body` with its sensors.

The model was used with MuJoCo 3.14.0, and works with MuJoCo 3.1.6 or newer.
