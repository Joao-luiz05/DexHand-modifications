# DexHand-modifications

A companion repository to the bachelor's thesis "A study of biomimicry applied to robot hands", by João Luiz Machado Junior, Mechatronics Engineering student at the University of Brasilia

-----------------------------------------------------------------------------------------------------------------------------
## About the research

The thesis studies how features of the human hand are, or could be, reproduced in robotic hands. After a review of hand anatomy, biomimicry and existing robotic hands, the open-source [DexHand V1](https://github.com/TheRobotStudio/V1.0-Dexhand), by The Robot Studio, was selected as a case study, assembled and evaluated. Its shortcomings were then used to propose directions for modifying the design.

## Why simulations

Although the DexHand was physically assembled and operational, its performance was evaluated in simulation, for two reasons:

* **Time** - the project schedule did not allow a complete experimental campaign.
* **Risk** - any test that could damage the hand would cause long delays, since repairs require reprinting parts, sourcing components and, because of the hand's sequential assembly, taking apart the forearm and wrist.

Simulations also make it possible to evaluate the mechanism before committing to changes, and to compare future modifications under the same conditions. The simulated model is ideal (no tendon slack, friction or printing tolerances), so its results are an **upper bound** on what the physical hand can do. Protocols for testing the physical hand are proposed in the thesis as future work.

## Page outline

* `License` - license of the DexHand design (CC BY-NC-SA 4.0), which also applies to the model derived from it
* `SolidWorks/` - the complete SolidWorks assembly of the DexHand, rebuilt with all its mates, from which the MuJoCo model was generated
* `MuJoCo/` - simulations of the DexHand in [MuJoCo](https://mujoco.org)
  * `DexHand_model/` - the MJCF model of the hand (`mjcf/DexHand.xml`) and its meshes, built from a SolidWorks assembly of the DexHand and corrected as described in Chapter 4 of the thesis
  * `Kapandji tests/` - scripts that place the ten target points of the Kapandji test of thumb opposition on the model, record in the MuJoCo viewer which ones the thumb reaches, and replay the recorded poses as an animation
  * `Workspace tests/` - scripts that measure the volume of space reachable by each fingertip, by the whole hand and by the thumb together with each finger, and render the motions of the hand

Each folder has its own README with requirements and instructions.

## License

* The DexHand design and the model derived from it: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), by [The Robot Studio](https://github.com/TheRobotStudio/V1.0-Dexhand)
* Scripts written for the thesis: [MIT license](https://opensource.org/license/mit)# DexHand-modifications

A companion repository to the bachelor's thesis "A study of biomimicry applied to robot hands", by João Luiz Machado Junior, Mechatronics Engineering student at the University of Brasilia

-----------------------------------------------------------------------------------------------------------------------------
## About the research

The thesis studies how features of the human hand are, or could be, reproduced in robotic hands. After a review of hand anatomy, biomimicry and existing robotic hands, the open-source [DexHand V1](https://github.com/TheRobotStudio/V1.0-Dexhand), by The Robot Studio, was selected as a case study, assembled and evaluated. Its shortcomings were then used to propose directions for modifying the design.

## Why simulations

Although the DexHand was physically assembled and operational, its performance was evaluated in simulation, for two reasons:

* **Time** - the project schedule did not allow a complete experimental campaign.
* **Risk** - any test that could damage the hand would cause long delays, since repairs require reprinting parts, sourcing components and, because of the hand's sequential assembly, taking apart the forearm and wrist.

Simulations also make it possible to evaluate the mechanism before committing to changes, and to compare future modifications under the same conditions. The simulated model is ideal (no tendon slack, friction or printing tolerances), so its results are an **upper bound** on what the physical hand can do. Protocols for testing the physical hand are proposed in the thesis as future work.

## Page outline

* `License` - license of the DexHand design (CC BY-NC-SA 4.0), which also applies to the model derived from it
* `SolidWorks/` - the complete SolidWorks assembly of the DexHand, rebuilt with all its mates, from which the MuJoCo model was generated
* `MuJoCo/` - simulations of the DexHand in [MuJoCo](https://mujoco.org)
  * `DexHand_model/` - the MJCF model of the hand (`mjcf/DexHand.xml`) and its meshes, built from a SolidWorks assembly of the DexHand and corrected as described in Chapter 4 of the thesis
  * `Kapandji tests/` - scripts that place the ten target points of the Kapandji test of thumb opposition on the model and record, in the MuJoCo viewer, which ones the thumb reaches
  * `Workspace tests/` - scripts that measure the volume of space reachable by each fingertip, by the whole hand and by the thumb together with each finger, and render the motions of the hand

Each folder has its own README with requirements and instructions.

## License

* The DexHand design and the model derived from it: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), by [The Robot Studio](https://github.com/TheRobotStudio/V1.0-Dexhand)
* Scripts written for the thesis: [MIT license](https://opensource.org/license/mit)
