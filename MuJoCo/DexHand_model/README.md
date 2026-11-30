# DexHand_browser_extractor_mjcf

MuJoCo model exported by sw2robot from the SolidWorks assembly `DexHand_browser_extractor`.

    mjcf/DexHand_browser_extractor.xml   the model
    mjcf/assets/      its binary-STL mesh assets

Load it with:

    import mujoco
    model = mujoco.MjModel.from_xml_path("mjcf/DexHand_browser_extractor.xml")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)   # the "home" keyframe

What the exporter derived from the CAD, rather than guessed:

* joint damping from each joint's own `effort / velocity` (N*m*s/rad): 3.185 on 27 joints
* contact spheres sized from each foot's own contact patch: `Index_tip_toe` r=0.003261 m, `Middle_tip_toe` r=0.003197 m, `Pinky_tip_toe` r=0.002094 m, `Ring_tip_toe` r=0.003275 m, `Thumb_tip_toe` r=0.001763 m
* IMU site `imu_in_body` and sensors `imu_ang_vel`, `imu_lin_vel`, `imu_lin_acc`, `root_angmom`
* `home` keyframe with the base at 0.1799 m, the height at which nothing is below the floor
