#!/usr/bin/env python3
"""
kapandji_animate.py - Replay the recorded Kapandji poses as a smooth animation.

Reads the poses saved by kapandji_manual.py (kapandji_manual/kapandji_manual.json) and
moves the hand through them in order, 1 to 10, following a minimum-jerk profile between
two poses (smooth start and stop).

By default the joint angles recorded at each target (qpos) are interpolated directly,
without physics, so every pose is reproduced exactly as it was recorded. With
--physics, the recorded actuator commands are interpolated instead and the simulation
runs with gravity and self-collision; the hand then settles where the actuators take
it, which can differ by a few millimetres from the recorded pose, since the final pose
depends on the path, the contacts and the sag of the actuators.

By default the hand returns to the neutral pose between two targets ("via home"),
which avoids the thumb dragging across the fingers; --direct goes straight from one
target to the next.

Two outputs:
  - viewer (default): plays the animation in the MuJoCo viewer, to watch or to record
    with a screen recorder;
  - --gif FILE: renders the animation off screen and saves it as a GIF (or an .mp4 if
    imageio-ffmpeg is installed and the file name ends in .mp4), with the number of
    the current position in a corner.

Usage:
    python kapandji_animate.py ../DexHand_model/mjcf/DexHand_kapandji.xml
    python kapandji_animate.py ../DexHand_model/mjcf/DexHand_kapandji.xml --gif kapandji.gif
    python kapandji_animate.py ../DexHand_model/mjcf/DexHand_kapandji.xml --gif kapandji.gif --direct --move 0.8 --hold 0.6
On macOS, run the viewer with `mjpython` instead of `python`. On headless Linux, set
MUJOCO_GL=egl for --gif.
"""
import argparse
import json
import os
import time

import mujoco
import numpy as np

GREEN = np.array([0, 0.85, 0.2, 1.0])
RED = np.array([1, 0, 0, 1.0])


def min_jerk(s):
    """Smooth 0 -> 1 profile with zero velocity and acceleration at both ends."""
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def load_poses(m, path, targets, use_qpos=True):
    """Joint states (qpos) or actuator commands (rad) of the recorded targets, in order."""
    with open(path) as f:
        saved = {r["target"]: r for r in json.load(f)}
    poses = []
    for k in targets:
        if k not in saved:
            print(f"warning: target {k} not in {path}; skipped")
            continue
        r = saved[k]
        if not r.get("valid", True):
            print(f"warning: target {k} was recorded with the back of the thumb; included anyway")
        if use_qpos:
            vec = np.array(r["qpos"], dtype=float)
            if vec.shape != (m.nq,):
                raise SystemExit(f"target {k}: qpos has {vec.size} values, the model has {m.nq}")
        else:
            vec = np.zeros(m.nu)
            for a in range(m.nu):
                name = m.actuator(a).name
                if name not in r["ctrl"]:
                    raise SystemExit(f"actuator {name} missing from target {k} in {path}")
                vec[a] = np.radians(r["ctrl"][name])
        poses.append((k, vec))
    if not poses:
        raise SystemExit("no poses to animate")
    return poses


def timeline(home, poses, move, hold, direct, start_hold):
    """List of segments (t_start, t_end, ctrl_from, ctrl_to, label, target)."""
    segs, t = [], 0.0
    segs.append((t, t + start_hold, home, home, None, None))
    t += start_hold
    prev = home
    for i, (k, c) in enumerate(poses):
        if not direct and i > 0:
            segs.append((t, t + move, prev, home, None, None))
            t += move
            prev = home
        segs.append((t, t + move, prev, c, k, None))
        t += move
        segs.append((t, t + hold, c, c, k, k))           # holding: target reached
        t += hold
        prev = c
    segs.append((t, t + move, prev, home, None, None))
    t += move
    segs.append((t, t + start_hold, home, home, None, None))
    return segs, t + start_hold


def command_at(segs, t):
    for t0, t1, a, b, label, reached in segs:
        if t <= t1:
            s = 0.0 if t1 == t0 else min_jerk((t - t0) / (t1 - t0))
            return a + s * (b - a), label, reached
    _, _, _, b, label, reached = segs[-1]
    return b, label, reached


def palm_camera(m, d, distance, azimuth=None, elevation=None):
    """Free camera looking at the hand from the palmar side (or at the given angles)."""
    cam = mujoco.MjvCamera()
    root = m.body("Wrist_lower").id
    ids = [b for b in range(m.nbody) if _under(m, b, root)]
    cam.lookat[:] = d.xpos[ids].mean(axis=0)
    j = m.joint("Middle_pitch").id
    x = d.xanchor[m.joint("Middle_knuckle").id] - d.xanchor[j]
    x /= np.linalg.norm(x)
    z = -np.cross(d.xaxis[j], x)                 # palmar direction (flexion is negative)
    z -= np.dot(z, x) * x
    z /= np.linalg.norm(z)
    f = -z                                       # camera looks against the palmar normal
    cam.azimuth = np.degrees(np.arctan2(f[1], f[0])) if azimuth is None else azimuth
    cam.elevation = np.degrees(np.arcsin(np.clip(f[2], -0.999, 0.999))) if elevation is None else elevation
    cam.distance = distance
    return cam


def _under(m, b, root):
    while b > 0:
        if b == root:
            return True
        b = m.body_parentid[b]
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml", help="model with the targets (DexHand_kapandji.xml)")
    ap.add_argument("--poses", default="kapandji_manual/kapandji_manual.json",
                    help="poses saved by kapandji_manual.py")
    ap.add_argument("--targets", type=int, nargs="+", default=list(range(1, 11)),
                    help="targets to visit, in order (default 1 to 10)")
    ap.add_argument("--move", type=float, default=1.2, help="duration of each movement (s)")
    ap.add_argument("--hold", type=float, default=0.8, help="time held at each target (s)")
    ap.add_argument("--start-hold", type=float, default=0.6, help="pause at the start and end (s)")
    ap.add_argument("--direct", action="store_true", help="go straight from target to target")
    ap.add_argument("--physics", action="store_true",
                    help="interpolate the actuator commands and simulate, instead of replaying the recorded joint angles")
    ap.add_argument("--no-targets", action="store_true", help="hide the red target spheres")
    ap.add_argument("--loop", action="store_true", help="viewer: repeat until the window is closed")
    ap.add_argument("--gif", metavar="FILE", help="render to a GIF (or .mp4) instead of opening the viewer")
    ap.add_argument("--fps", type=int, default=25, help="frames per second of the GIF")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--distance", type=float, default=0.34, help="camera distance (m)")
    ap.add_argument("--azimuth", type=float, help="camera azimuth (deg); default: palmar view")
    ap.add_argument("--elevation", type=float, help="camera elevation (deg); default: palmar view")
    ap.add_argument("--no-label", action="store_true", help="GIF: no position number in the corner")
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(args.xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    kinematic = not args.physics
    home = d.qpos.copy() if kinematic else np.zeros(m.nu)   # home pose
    poses = load_poses(m, args.poses, args.targets, use_qpos=kinematic)
    segs, total = timeline(home, poses, args.move, args.hold, args.direct, args.start_hold)
    print(f"{len(poses)} poses, {total:.1f} s of animation")

    sites = {}
    for k, _ in poses:
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"kapandji_{k}")
        if sid >= 0:
            sites[k] = sid
            m.site_rgba[sid] = RED

    def advance_to(t_target):
        if kinematic:                            # set the interpolated joint state directly
            q, label, reached = command_at(segs, t_target)
            d.qpos[:] = q
            d.qvel[:] = 0
            d.time = t_target
            mujoco.mj_forward(m, d)
        else:                                    # drive the actuators and simulate
            while d.time < t_target:
                ctrl, label, reached = command_at(segs, d.time)
                d.ctrl[:] = ctrl
                mujoco.mj_step(m, d)
            _, label, reached = command_at(segs, d.time)
        for k, sid in sites.items():
            m.site_rgba[sid] = GREEN if reached == k else RED
        return None, label, reached

    if args.gif:
        render_gif(m, d, args, advance_to, total)
        return

    from mujoco import viewer as mj_viewer      # imported here: not needed for --gif
    with mj_viewer.launch_passive(m, d) as v:
        with v.lock():
            v.opt.sitegroup[5] = 0 if args.no_targets else 1
            cam = palm_camera(m, d, args.distance, args.azimuth, args.elevation)
            v.cam.lookat[:], v.cam.distance = cam.lookat, cam.distance
            v.cam.azimuth, v.cam.elevation = cam.azimuth, cam.elevation
        while v.is_running():
            wall0, sim0 = time.time(), d.time
            while v.is_running() and d.time < total:
                with v.lock():
                    advance_to(min(sim0 + (time.time() - wall0), total))
                v.sync()
                time.sleep(0.005)
            if not args.loop:
                print("Done; close the viewer window to exit.")
                while v.is_running():
                    time.sleep(0.05)
                break
            with v.lock():                       # restart from the beginning
                mujoco.mj_resetDataKeyframe(m, d, 0)
                d.time = 0.0


def render_gif(m, d, args, advance_to, total):
    from PIL import Image, ImageDraw, ImageFont
    if args.gif.lower().endswith(".mp4"):
        try:
            import imageio.v2 as iio
            import imageio_ffmpeg  # noqa: F401  (provides the MP4 encoder)
        except ImportError:
            raise SystemExit("saving as MP4 needs imageio and imageio-ffmpeg: "
                             "pip install imageio imageio-ffmpeg")
    w, h = args.width, args.height
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, w)
    m.vis.global_.offheight = max(m.vis.global_.offheight, h)
    for g in range(m.ngeom):                     # hide the floor
        if m.geom_bodyid[g] == 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_rgba[g, 3] = 0.0
    opt = mujoco.MjvOption()
    opt.sitegroup[5] = 0 if args.no_targets else 1
    cam = palm_camera(m, d, args.distance, args.azimuth, args.elevation)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", int(h * 0.05))
    except OSError:
        font = ImageFont.load_default()
    frames = []
    n = int(round(total * args.fps))
    with mujoco.Renderer(m, h, w) as r:
        for i in range(n + 1):
            _, label, _ = advance_to(i / args.fps)
            r.update_scene(d, camera=cam, scene_option=opt)
            img = Image.fromarray(r.render())
            if label is not None and not args.no_label:
                ImageDraw.Draw(img).text((int(w * 0.05), int(h * 0.04)), str(label), font=font, fill="white")
            frames.append(img)
            if i % args.fps == 0:
                print(f"\r  rendering {i / args.fps:5.1f} / {total:.1f} s", end="", flush=True)
    print()
    out = args.gif
    if out.lower().endswith(".mp4"):
        iio.mimsave(out, [np.asarray(f) for f in frames], fps=args.fps)
    else:
        frames = [f.convert("P", palette=Image.ADAPTIVE, colors=256) for f in frames]
        frames[0].save(out, save_all=True, append_images=frames[1:], loop=0,
                       duration=round(1000 / args.fps), optimize=True)
    print(f"Saved {out} ({len(frames)} frames, {os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
