#!/usr/bin/env python3
"""
kapandji_manual.py - Interactive Kapandji test of the DexHand in MuJoCo.

Opens the MuJoCo viewer with the model produced by kapandji_targets.py. You pose
the hand yourself with the actuator sliders (right panel, "Control"). The script
watches the ten Kapandji targets while the simulation runs:

  - When the thumb's distal phalanx comes within --tol (default 2 mm) of a target,
    the target turns green and a message is printed. If the contact is held for
    --hold seconds (default 0.5 s), the distance, the part of the thumb that faces
    the target (pad, side, tip or back) and the pose are recorded, and a render of
    the current view is saved to the output folder.
  - When the thumb moves away again, the target turns back to red.

Keys (click the viewer window first):
  F5  save again every target currently in contact (overwrites its render/pose)
  F6  print the current status of all targets

The results (kapandji_manual.json and kapandji_manual.csv, in the output folder) are
saved every time a target is recorded, and again when the script ends, however it
ends (closing the window, Ctrl+C). The score is printed at the end. An existing
kapandji_manual.json is moved to kapandji_manual_previous.json at the start, unless
--resume is given, in which case its targets are kept and new recordings are added.

Contact rule: the distance is measured from the collision geometry of the thumb's
distal phalanx to the target point. The face of the thumb is classified from the
outward normal of its surface where it faces the target body: tip (within 45 deg of
the phalanx axis), pad (within 60 deg of the palmar direction), side (up to
--max-angle) or back (beyond it). Contacts with the back are reported but not counted.

Usage:
    python kapandji_manual.py DexHand_kapandji.xml
    python kapandji_manual.py DexHand_kapandji.xml --out manual_results --tol 0.002
    python kapandji_manual.py DexHand_kapandji.xml --render-saved     # re-render saved poses only
On macOS, run it with `mjpython` instead of `python`. Renders need `pip install pillow`.
"""
import argparse
import csv
import json
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

N_TARGETS = 10

KEY_F5, KEY_F6 = 294, 295
RED, GREEN = np.array([1, 0, 0, 1.0]), np.array([0, 0.85, 0.2, 1.0])
DESCRIPTIONS = {
    1: "radial side, proximal phalanx of the index", 2: "radial side, middle phalanx of the index",
    3: "tip of the index", 4: "tip of the middle finger", 5: "tip of the ring finger",
    6: "tip of the little finger", 7: "DIP crease of the little finger",
    8: "PIP crease of the little finger", 9: "MCP crease of the little finger",
    10: "distal palmar crease",
}


# ------------------------------------------------------------------ targets and thumb
def collision_geoms(m, body_ids):
    return [g for g in range(m.ngeom)
            if m.geom_bodyid[g] in body_ids and (m.geom_contype[g] or m.geom_conaffinity[g])]


class Targets:
    """The ten Kapandji targets and the distal phalanx of the thumb.

    Distance: from the collision geometry of the thumb's distal phalanx to the target
    point (the centre of the target's marker sphere).
    Thumb face: from the outward normal of the thumb surface where it faces the target
    body, relative to the axis and the palmar direction of the distal phalanx:
        tip   normal within 45 deg of the phalanx axis (pointing distally)
        pad   otherwise, within 60 deg of the palmar direction
        side  between 60 deg and max_angle from the palmar direction
        back  beyond max_angle (contacts with the back of the thumb are not counted)
    """

    def __init__(self, m, d, max_angle=120.0):
        self.m, self.d, self.max_angle = m, d, max_angle
        try:
            self.tip_body = m.body("Thumb_tip").id
            self.tip_joint = m.joint("Thumb_tip").id     # joint at the base of the distal phalanx
            self.end = m.site("thumb_end").id            # distal end of the thumb
            self.targets = {}
            for k in range(1, N_TARGETS + 1):
                site = m.site(f"kapandji_{k}").id
                marker = m.geom(f"kapandji_{k}_marker").id
                b = m.site_bodyid[site]
                self.targets[k] = dict(k=k, site=site, marker=marker, body=b,
                                       r=m.geom_size[marker, 0], body_geoms=collision_geoms(m, {b}))
        except KeyError as e:
            raise SystemExit(f"Element not found in the model ({e}). Use the model produced by "
                             f"kapandji_targets.py (e.g. DexHand_kapandji.xml).")
        self.tip_geoms = collision_geoms(m, {self.tip_body})

    def thumb_frame(self):
        """Axis direction u and palmar direction n of the thumb's distal phalanx.
        The palmar direction is the one the phalanx moves in when it flexes (negative angles)."""
        d = self.d
        base = d.xanchor[self.tip_joint]
        u = d.site_xpos[self.end] - base
        u = u / np.linalg.norm(u)
        n = -np.cross(d.xaxis[self.tip_joint], u)
        n -= np.dot(n, u) * u
        return u, n / np.linalg.norm(n)

    def thumb_part(self, normal):
        u, n = self.thumb_frame()
        if np.dot(normal, u) >= np.cos(np.radians(45)):
            return "tip"
        r = normal - np.dot(normal, u) * u
        if np.linalg.norm(r) < 1e-9:
            return "tip"
        ang = np.degrees(np.arccos(np.clip(np.dot(r, n) / np.linalg.norm(r), -1, 1)))
        return "pad" if ang <= 60 else "side" if ang <= self.max_angle else "back"

    def contact_normal(self, g_thumb, t):
        """Outward normal of the thumb surface where it faces the target body: the direction
        between the closest points of the two convex surfaces, or MuJoCo's contact frame if
        the surfaces touch exactly."""
        m, d = self.m, self.d
        best = None
        for gb in t["body_geoms"]:
            ft = np.zeros(6)
            dist = mujoco.mj_geomDistance(m, d, g_thumb, gb, 0.05, ft)
            if best is None or dist < best[0]:
                best = (dist, ft, gb)
        dist, ft, gb = best
        v = ft[3:] - ft[:3]                           # thumb point -> target-body point
        if np.linalg.norm(v) > 1e-7:
            return np.sign(dist if dist != 0 else 1) * v / np.linalg.norm(v)
        for i in range(d.ncon):
            c = d.contact[i]
            if {c.geom1, c.geom2} == {g_thumb, gb}:
                nrm = c.frame[:3].copy()              # points from geom1 to geom2
                return nrm if c.geom1 == g_thumb else -nrm
        return d.site_xpos[t["site"]] - ft[:3]

    def measure(self, t):
        """(distance from the thumb's distal phalanx to the target point, face of the thumb)."""
        best = None
        for g in self.tip_geoms:
            ft = np.zeros(6)
            dm = mujoco.mj_geomDistance(self.m, self.d, g, t["marker"], 0.5, ft)
            dist = max(dm + t["r"], 0.0)              # to the centre of the marker sphere
            if best is None or dist < best[0]:
                best = (dist, g)
        dist, g = best
        return dist, self.thumb_part(self.contact_normal(g, t))


def save_png(img, path):
    try:
        from PIL import Image
        Image.fromarray(img).save(path)
    except ImportError:
        import imageio.v3 as iio
        iio.imwrite(path, img)


class Monitor:
    """Checks the targets on the shared MjData and keeps the results."""

    def __init__(self, m, d, args):
        self.m, self.d, self.args = m, d, args
        self.test = Targets(m, d, args.max_angle)       # measures on the viewer's data
        self.inside = {k: False for k in range(1, N_TARGETS + 1)}
        self.results = {}
        self.entered = {}                                # target -> sim time it was reached

    def check(self):
        """Update the state of every target.
        Returns (newly reached targets, targets whose contact has been held for --hold s)."""
        new, held = [], []
        for k, t in self.test.targets.items():
            dist, part = self.test.measure(t)
            touching = dist <= self.args.tol
            if touching and not self.inside[k]:
                new.append(k)
                self.entered[k] = self.d.time
            if touching and k in self.entered and self.d.time - self.entered[k] >= self.args.hold:
                held.append((k, dist, part))
                del self.entered[k]                      # record once per contact
            if not touching:
                self.entered.pop(k, None)
            self.inside[k] = touching
        return new, held

    def snapshot(self, k, dist, part):
        m, d = self.m, self.d
        self.results[k] = dict(
            target=k, description=DESCRIPTIONS[k], distance_mm=round(dist * 1000, 3), thumb_part=part,
            valid=part != "back", time_s=round(d.time, 3),
            ctrl={m.actuator(a).name: round(float(np.degrees(d.ctrl[a])), 2) for a in range(m.nu)},
            qpos=[float(v) for v in d.qpos],
        )

    def status(self):
        lines = []
        for k, t in self.test.targets.items():
            dist, part = self.test.measure(t)
            saved = "saved" if k in self.results else "-"
            part = part if dist < 0.01 else ""           # the facing part only matters when close
            lines.append(f"  {k:2d}  {dist * 1000:7.2f} mm  {part:5s}  {saved:6s} {DESCRIPTIONS[k]}")
        return "\n".join(lines)


class Shooter:
    """Offscreen renders from the viewer's current camera."""

    def __init__(self, m, w=1280, h=960):
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, w)
        m.vis.global_.offheight = max(m.vis.global_.offheight, h)
        self.r = mujoco.Renderer(m, h, w)

    def shoot(self, d, cam, opt, path):
        self.r.update_scene(d, camera=cam, scene_option=opt)
        save_png(self.r.render(), path)


def save_results(mon, out):
    """Write kapandji_manual.json and .csv with every target recorded so far.
    Called after each recording, so that nothing is lost if the script is interrupted."""
    os.makedirs(out, exist_ok=True)
    jpath = os.path.join(out, "kapandji_manual.json")
    with open(jpath + ".tmp", "w") as f:          # write, then replace: never a half-written file
        json.dump([mon.results[k] for k in sorted(mon.results)], f, indent=2)
    os.replace(jpath + ".tmp", jpath)
    cpath = os.path.join(out, "kapandji_manual.csv")
    with open(cpath + ".tmp", "w", newline="") as f:
        w = csv.writer(f)
        names = [mon.m.actuator(a).name for a in range(mon.m.nu)]
        w.writerow(["target", "description", "distance_mm", "thumb_part", "valid"] + [n + "_deg" for n in names])
        for k in sorted(mon.results):
            r = mon.results[k]
            w.writerow([k, r["description"], r["distance_mm"], r["thumb_part"], r["valid"]]
                       + [r["ctrl"].get(n, "") for n in names])
    os.replace(cpath + ".tmp", cpath)


def write_results(mon, out):
    save_results(mon, out)
    reached = [k for k, r in mon.results.items() if r["valid"]]
    score = max(reached) if reached else 0
    gaps = [k for k in range(1, score) if k not in reached]
    print("\nResults:")
    for k in range(1, N_TARGETS + 1):
        r = mon.results.get(k)
        print(f"  {k:2d}  " + (f"reached  {r['distance_mm']:5.2f} mm  {r['thumb_part']}"
                               + ("" if r["valid"] else "  (back of the thumb: not counted)")
                               if r else "not reached"))
    print(f"Kapandji score: {score}" + (f"  (positions below the score not reached: {gaps})" if gaps else ""))
    print(f"Saved to {out}/kapandji_manual.json and .csv")


def render_saved(m, args):
    """Re-render the poses stored in kapandji_manual.json (no viewer)."""
    with open(os.path.join(args.out, "kapandji_manual.json")) as f:
        saved = json.load(f)
    d = mujoco.MjData(m)
    shooter = Shooter(m)
    opt = mujoco.MjvOption()
    opt.sitegroup[5] = 1
    for r in saved:
        d.qpos[:] = r["qpos"]
        mujoco.mj_forward(m, d)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = d.site_xpos[m.site(f"kapandji_{r['target']}").id]
        cam.distance, cam.azimuth, cam.elevation = args.cam_distance, args.cam_azimuth, args.cam_elevation
        path = os.path.join(args.out, f"kapandji_{r['target']:02d}_rerender.png")
        shooter.shoot(d, cam, opt, path)
        print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("--out", default="kapandji_manual", help="output folder")
    ap.add_argument("--tol", type=float, default=0.002, help="contact distance (m), default 2 mm")
    ap.add_argument("--max-angle", type=float, default=120,
                    help="limit between the side and the back of the thumb (deg)")
    ap.add_argument("--hold", type=float, default=0.5,
                    help="seconds a contact must be held before it is recorded (default 0.5)")
    ap.add_argument("--no-render", action="store_true", help="save poses only, no renders")
    ap.add_argument("--resume", action="store_true",
                    help="keep the targets already saved in the output folder and add new ones")
    ap.add_argument("--render-saved", action="store_true",
                    help="re-render the poses saved in the output folder and exit")
    ap.add_argument("--cam-distance", type=float, default=0.25)
    ap.add_argument("--cam-azimuth", type=float, default=90)
    ap.add_argument("--cam-elevation", type=float, default=-20)
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(args.xml)
    if args.render_saved:
        render_saved(m, args)
        return

    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    mon = Monitor(m, d, args)                            # exits early if the model lacks the targets
    os.makedirs(args.out, exist_ok=True)
    previous = os.path.join(args.out, "kapandji_manual.json")
    if os.path.exists(previous):
        if args.resume:
            with open(previous) as f:
                mon.results = {r["target"]: r for r in json.load(f)}
            print(f"Resuming: {len(mon.results)} target(s) loaded from {previous}")
        else:
            backup = os.path.join(args.out, "kapandji_manual_previous.json")
            os.replace(previous, backup)
            print(f"Previous results moved to {backup} (use --resume to continue them instead)")
    sites = {k: t["site"] for k, t in mon.test.targets.items()}
    for s in sites.values():
        m.site_rgba[s] = RED

    shooter = None
    if not args.no_render:
        try:
            shooter = Shooter(m)
        except Exception as e:
            print(f"warning: renders disabled ({e}); poses are still saved, "
                  f"use --render-saved later to render them")

    requests = []

    def on_key(key):
        if key in (KEY_F5, KEY_F6):
            requests.append(key)

    print(__doc__.split("Keys")[0].strip().splitlines()[0])
    print("Pose the hand with the sliders in the 'Control' panel. Targets turn green when reached.")
    print("F5: save again the targets currently in contact   F6: print status   close the window to finish\n")

    try:
        run_viewer(m, d, args, mon, sites, shooter, requests, on_key)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        write_results(mon, args.out)


def run_viewer(m, d, args, mon, sites, shooter, requests, on_key):
    with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as v:
        with v.lock():
            v.opt.sitegroup[5] = 1                       # show the targets
        check_every = max(1, int(0.02 / m.opt.timestep))  # check targets every ~20 ms
        step = 0
        while v.is_running():
            t0 = time.time()
            with v.lock():
                mujoco.mj_step(m, d)
                step += 1
                new, held = mon.check() if step % check_every == 0 else ([], [])
                for k in new:
                    print(f"Target {k} touched: {DESCRIPTIONS[k]} - hold for {args.hold:g} s to record it")
                for k in sites:
                    m.site_rgba[sites[k]] = GREEN if mon.inside[k] else RED
                todo = list(requests)
                requests.clear()
                if KEY_F5 in todo:
                    held += [(k, *mon.test.measure(mon.test.targets[k])) for k in sites if mon.inside[k]]
                for k, dist, part in held:
                    mon.snapshot(k, dist, part)
                    note = "" if part != "back" else "  WARNING: back of the thumb (not counted)"
                    print(f"Target {k} recorded: {DESCRIPTIONS[k]}  ({dist * 1000:.2f} mm, {part}){note}")
                    try:
                        save_results(mon, args.out)
                        print(f"  pose saved: {os.path.join(args.out, 'kapandji_manual.json')}")
                    except OSError as e:
                        print(f"  could not save the results ({e})")
                    if shooter:
                        cam = mujoco.MjvCamera()
                        cam.type, cam.lookat[:] = v.cam.type, v.cam.lookat
                        cam.distance, cam.azimuth, cam.elevation = v.cam.distance, v.cam.azimuth, v.cam.elevation
                        cam.fixedcamid, cam.trackbodyid = v.cam.fixedcamid, v.cam.trackbodyid
                        opt = mujoco.MjvOption()
                        opt.sitegroup[:] = v.opt.sitegroup
                        opt.geomgroup[:] = v.opt.geomgroup
                        path = os.path.join(args.out, f"kapandji_{k:02d}.png")
                        try:
                            shooter.shoot(d, cam, opt, path)
                            print(f"  render saved: {path}")
                        except Exception as e:
                            print(f"  render failed ({e}); pose saved, use --render-saved later")
                            shooter = None
                if KEY_F6 in todo:
                    print("Status:\n" + mon.status())
            v.sync()
            dt = m.opt.timestep - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
