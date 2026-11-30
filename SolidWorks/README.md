# DexHand V1 — SolidWorks assembly

Complete SolidWorks assembly of the [DexHand V1](https://github.com/TheRobotStudio/V1.0-Dexhand),
rebuilt for the undergraduate thesis *A study of biomimicry applied to robotic hands*
(Universidade de Brasília). It is the source from which the MuJoCo model in
`../MuJoCo/DexHand_model` was generated.

## Contents

| Path | Contents |
|---|---|
| `Part files/` | Pack and Go folder with the top-level assembly, `Complete_DexHand.SLDASM`, and every part and subassembly it references |
                | `Complete_DexHand.STEP` | Neutral export of the complete assembly (geometry only, without mates) |

The assembly has 139 components, organized in 24 subassemblies (hand, wrist and forearm).

## Why the assembly was rebuilt

The developers of the DexHand provide the model as a set of isolated STL files and as an
assembly in Onshape, which could not be imported into SolidWorks without losing the mates
between its parts. The assembly was therefore rebuilt in SolidWorks from the individual
parts, with every mate defined by hand.

## How it was used

The mates define the joints of the hand: each movable mate became a joint of the robot model.
The assembly was exported through two routes:

1. **sw2robot** ([solidworks_urdf_exporter2](https://github.com/jsk-ros-pkg/solidworks_urdf_exporter2)),
   which reads the kinematic tree and joint axes from the mates. Its editor was used to set
   the joint types, the link names and the joint limits; the limits were set by hand, starting
   from sw2robot's automatic joint sweep, so that every joint stops before its parts collide.
2. **SolidWorks to URDF Exporter** ([sw_urdf_exporter](https://wiki.ros.org/sw_urdf_exporter)),
   an add-in whose URDF output was converted to MJCF.

The two results were merged by hand into the MuJoCo model, which was then corrected as
described in Chapter 4 of the thesis.

Note: in this assembly, the PIP and DIP joints of the fingers are slightly flexed or
hyperextended. This was corrected in the MuJoCo model by redefining the joint reference
angles, not in the CAD; a new export from this assembly would need the same correction.

## Opening the files

- **SolidWorks:** open `DexHand_assembly/Complete_DexHand.SLDASM`. The files were saved with
  **SolidWorks 2025** and can only be opened with SolidWorks 2025 or a newer version.
- **Other CAD software:** use `DexHand.step`, which contains the geometry of every part in its
  assembled position, but not the mates.

## License

The DexHand design is the result of a project authored by
[The Robot Studio](https://github.com/TheRobotStudio/V1.0-Dexhand), licensed by its authors under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This assembly is derived
from that design and is distributed under the same license, with credit to the original
project (see `../License`).
