#!/usr/bin/env python3
"""
workspace.py - Reachable workspace of the DexHand in MuJoCo: volumes, projections and
ghost renders (thesis "A study of biomimicry applied to robotic hands", Chapter 4).

The model must contain the fingertip reference sites written by
../Kapandji tests/kapandji_targets.py (DexHand_kapandji.xml):
    thumb: "thumb_pad"; index, middle, ring, little: "kapandji_3" ... "kapandji_6"
i.e. the pads of the distal phalanges, the points that touch in the Kapandji test.

Commands
--------
volume   For each digit, its actuators are sampled uniformly within their control
         ranges, the joint couplings (equality constraints) are applied, poses in which
         any two links interpenetrate by more than --pen-tol are discarded, and the
         position of the pad is recorded. Volumes are measured by voxel occupancy
         (cubes of --voxel mm) after a one-voxel morphological closing that fills the
         gaps between samples; the convex hull is reported for comparison. Rows:
           - each digit, wrist neutral, other digits at home
           - all digits together, wrist neutral
           - shared workspace of the thumb and each finger (voxels reached by both pads)
           - all digits with the wrist moving: the digit workspaces are carried rigidly
             through a grid of wrist poses fine enough for the tips to move about one voxel
         The volume with half of the samples is printed as a convergence check. Points are
         expressed in a hand frame defined in the home pose: origin at the middle-finger
         MCP joint, x along the middle finger (distal), z palmar, y = z cross x (ulnar).
post     Shared workspaces and point-cloud projections recomputed from the saved points
         (workspace_points.npz), without sampling again.
ghosts   Renders of one motion per figure: one limit of the motion fully opaque
         (reference), the neutral pose as the faintest ghost and the opposite limit as an
         intermediate ghost. Each pose is rendered separately as a solid image and the
         images are blended with depth, so each ghost is a transparent copy of the whole
         hand without its inner parts showing through.
compose  Crops the empty margins of several renders and places them side by side,
         labelled (a), (b), (c)..., as in the thesis figure.

Wrist: by default Wrist_lower_pitch and Wrist_upper_yaw, the two wrist motions of the
physical hand. The model's additional joint between the wrist and the palm
(Wrist_upper_pitch_3, almost parallel to wrist flexion) is kept neutral unless given
with --wrist.

Defaults reproduce the thesis results (seed 0): 200 000 poses per finger and
1 600 000 for the thumb, 2 mm voxels.
"""
import argparse
import csv
import os

import mujoco
import numpy as np

DIGITS = {
    "Thumb":  dict(site="thumb_pad", acts=["thumb_yaw_act", "thumb_roll_act", "thumb_pitch_act", "Thumb_tip_act"]),
    "Index":  dict(site="kapandji_3", acts=["Index_yaw_act", "Index_pitch_act", "Index_tip_act"]),
    "Middle": dict(site="kapandji_4", acts=["Middle_yaw_act", "Middle_pitch_act", "Middle_tip_act"]),
    "Ring":   dict(site="kapandji_5", acts=["Ring_yaw_act", "Ring_pitch_act", "Ring_tip_act"]),
    "Little": dict(site="kapandji_6", acts=["Pinky_yaw_act", "Pinky_pitch_act", "Pinky_tip_act"]),
}
DEFAULT_WRIST = ["Wrist_lower_pitch_act", "Wrist_upper_yaw_act"]


# ------------------------------------------------------------------ model helpers
def apply_equalities(m, q, driven=()):
    """Enforce the joint equality constraints on a qpos vector.
    Constraint: y - y0 = a0 + a1 (x - x0) + ..., y = joint1, x = joint2. If joint1 is
    driven (imposed by an actuator), the linear constraint is solved for joint2."""
    for e in range(m.neq):
        if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        j1, j2 = m.eq_obj1id[e], m.eq_obj2id[e]
        a = m.eq_data[e, :5]
        i1 = m.jnt_qposadr[j1]
        if j2 < 0:
            q[i1] = m.qpos0[i1] + a[0]
            continue
        i2 = m.jnt_qposadr[j2]
        if i1 in driven:
            q[i2] = m.qpos0[i2] + (q[i1] - m.qpos0[i1] - a[0]) / a[1]
        else:
            x = q[i2] - m.qpos0[i2]
            q[i1] = m.qpos0[i1] + a[0] + a[1] * x + a[2] * x**2 + a[3] * x**3 + a[4] * x**4
    return q


def load_model(path):
    m = mujoco.MjModel.from_xml_path(path)
    missing = [d["site"] for d in DIGITS.values() if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, d["site"]) < 0]
    if missing:
        raise SystemExit(f"The model has no site(s) {missing}. Use the model written by "
                         f"'../Kapandji tests/kapandji_targets.py' (DexHand_kapandji.xml).")
    return m


class Hand:
    def __init__(self, m):
        self.m = m
        self.d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, self.d, 0)
        self.home = self.d.qpos.copy()
        mujoco.mj_forward(m, self.d)
        # hand frame in the home pose
        d = self.d
        mcp = d.xanchor[m.joint("Middle_pitch").id].copy()
        pip = d.xanchor[m.joint("Middle_knuckle").id].copy()
        ax = d.xaxis[m.joint("Middle_pitch").id]
        x = (pip - mcp) / np.linalg.norm(pip - mcp)
        z = -np.cross(ax, x)                      # flexion is negative: palmar = -(axis x r)
        z -= np.dot(z, x) * x
        z /= np.linalg.norm(z)
        y = np.cross(z, x)
        self.origin, self.R = mcp, np.vstack([x, y, z])   # rows: hand axes in world coordinates
        self.eqs = []                                     # joint couplings, precomputed
        for e in range(m.neq):
            if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
                continue
            j1, j2 = m.eq_obj1id[e], m.eq_obj2id[e]
            i1 = int(m.jnt_qposadr[j1])
            i2 = None if j2 < 0 else int(m.jnt_qposadr[j2])
            self.eqs.append((i1, i2, m.eq_data[e, :5].copy(), m.qpos0[i1],
                             None if i2 is None else m.qpos0[i2]))

    def act(self, name):
        try:
            a = self.m.actuator(name).id
        except KeyError:
            raise SystemExit(f"actuator '{name}' not found in the model")
        return a, self.m.jnt_qposadr[self.m.actuator_trnid[a, 0]], self.m.actuator_ctrlrange[a]

    def set_pose(self, values):
        """values: {actuator name: joint value (rad)}; the rest stays at home."""
        adrs = [self.act(n)[1] for n in values]
        self.set_q(adrs, list(values.values()))

    def set_q(self, adrs, vals):
        """Fast path: set the joints at qpos addresses `adrs`, then apply the couplings."""
        q = self.home.copy()
        q[adrs] = vals
        driven = set(adrs)
        for i1, i2, a, y0, x0 in self.eqs:
            if i2 is None:
                q[i1] = y0 + a[0]
            elif i1 in driven:
                q[i2] = x0 + (q[i1] - y0 - a[0]) / a[1]
            else:
                x = q[i2] - x0
                q[i1] = y0 + a[0] + a[1] * x + a[2] * x * x + a[3] * x**3 + a[4] * x**4
        self.d.qpos[:] = q

    def to_hand(self, p):
        return (p - self.origin) @ self.R.T


# ------------------------------------------------------------------ volumes
def sample_points(hand, acts, site, n, pen_tol, rng):
    """Fingertip positions (world, m) for n random poses of the given actuators."""
    m, d = hand.m, hand.d
    info = [hand.act(a) for a in acts]
    lo = np.array([r[0] for _, _, r in info])
    hi = np.array([r[1] for _, _, r in info])
    adrs = [a for _, a, _ in info]
    sid = m.site(site).id
    pts, rejected = [], 0
    for x in lo + rng.random((n, len(acts))) * (hi - lo):
        hand.set_q(adrs, x)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)                 # contacts of this pose
        if d.ncon and (d.contact.dist[:d.ncon] < -pen_tol).any():
            rejected += 1
            continue
        pts.append(d.site_xpos[sid].copy())
    return np.array(pts), rejected


class Grid:
    """Occupancy grid in the hand frame (mm), with voxels of edge `voxel` mm."""

    def __init__(self, voxel, lo, hi):
        self.v = voxel
        self.lo = np.floor(np.asarray(lo) / voxel).astype(int) - 2
        self.shape = tuple(np.floor(np.asarray(hi) / voxel).astype(int) + 3 - self.lo)
        self.occ = np.zeros(self.shape, dtype=bool)

    def add(self, pts_mm):
        idx = np.floor(pts_mm / self.v).astype(int) - self.lo
        ok = np.all((idx >= 0) & (idx < self.shape), axis=1)
        idx = idx[ok]
        self.occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    def closed(self):
        """Morphological closing (one voxel): fills the gaps left between samples."""
        try:
            from scipy.ndimage import binary_closing
        except ImportError:
            return self.occ
        return binary_closing(self.occ, structure=np.ones((3, 3, 3), bool), iterations=1)

    def volume(self, closing=True):
        return (self.closed() if closing else self.occ).sum() * self.v**3   # mm^3

    def centers(self, closing=True):
        occ = self.closed() if closing else self.occ
        return (np.argwhere(occ) + self.lo + 0.5) * self.v


def grid_for(pts_mm, voxel, margin=10.0):
    return Grid(voxel, pts_mm.min(axis=0) - margin, pts_mm.max(axis=0) + margin)


def hull_volume(pts):
    try:
        from scipy.spatial import ConvexHull
        return ConvexHull(pts).volume if len(pts) >= 4 else 0.0
    except Exception:
        return float("nan")


def digit_carrier(m, acts):
    """Body that carries a digit: the parent of the body of its first actuated joint."""
    bodies = [m.jnt_bodyid[m.actuator_trnid[m.actuator(a).id, 0]] for a in acts]
    b = min(bodies, key=lambda x: _depth(m, x))
    return m.body_parentid[b]


def _depth(m, b):
    k = 0
    while b > 0:
        b, k = m.body_parentid[b], k + 1
    return k


def run_volume(args):
    m = load_model(args.xml)
    hand = Hand(m)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    try:
        import scipy.ndimage  # noqa: F401
        closing = True
    except ImportError:
        closing = False
        print("warning: scipy not installed - volumes are computed without gap filling "
              "and will be underestimated")
    rows, clouds, grids = [], {}, {}

    def row(name, grid, pts_mm, valid, samples, conv=None):
        ext = pts_mm.max(axis=0) - pts_mm.min(axis=0)
        r = dict(name=name, vol_cm3=grid.volume(closing) / 1000, raw_cm3=grid.volume(False) / 1000,
                 hull_cm3=hull_volume(pts_mm) / 1000, ext=ext, valid=valid, samples=samples,
                 vol50=np.nan)
        if conv is not None:
            r["vol50"] = conv / 1000
        rows.append(r)

    # ---- each digit, wrist neutral
    for name, dg in DIGITS.items():
        n = args.thumb_samples if name == "Thumb" else args.samples
        print(f"{name}: sampling {n} poses ({len(dg['acts'])} actuators)...")
        world, rej = sample_points(hand, dg["acts"], dg["site"], n, args.pen_tol, rng)
        pts = hand.to_hand(world) * 1000.0
        half = grid_for(pts, args.voxel)
        half.add(pts[: len(pts) // 2])
        g = grid_for(pts, args.voxel)
        g.add(pts)
        clouds[name], grids[name] = (world, pts), g
        row(name, g, pts, len(pts), n, conv=half.volume(closing))

    # ---- all digits, wrist neutral
    allp = np.vstack([c[1] for c in clouds.values()])
    gall = grid_for(allp, args.voxel)
    for name in DIGITS:
        gall.add(grids[name].centers(closing))
    row("All digits (wrist neutral)", gall, allp, len(allp), sum(r["samples"] for r in rows))

    # ---- shared workspace of the thumb and each finger (pinch region), wrist neutral:
    # voxels reached by both the thumb pad and the pad of the finger
    occ = {}
    for name in DIGITS:
        gi = Grid(args.voxel, gall.lo * args.voxel + 2 * args.voxel, (gall.lo + gall.shape) * args.voxel - 3 * args.voxel)
        gi.lo, gi.shape = gall.lo, gall.shape
        gi.occ = np.zeros(gall.shape, dtype=bool)
        gi.add(grids[name].centers(closing))
        occ[name] = gi.occ
    for name in ("Index", "Middle", "Ring", "Little"):
        both = occ["Thumb"] & occ[name]
        n = int(both.sum())
        ext = np.zeros(3)
        if n:
            idx = np.argwhere(both)
            ext = (idx.max(axis=0) - idx.min(axis=0) + 1) * args.voxel
        rows.append(dict(name=f"Thumb and {name} (shared)", vol_cm3=n * args.voxel**3 / 1000,
                         raw_cm3=np.nan, hull_cm3=np.nan, ext=ext, valid=n, samples=0, vol50=np.nan))

    # ---- all digits with the wrist moving: the digit workspaces (already free of
    # self-collision) are carried rigidly by the wrist through a grid of wrist poses.
    if not args.no_wrist:
        m_, d = hand.m, hand.d
        winfo = [hand.act(a) for a in args.wrist]
        r_max = max(np.linalg.norm(c[0] - d.xanchor[m.actuator_trnid[winfo[0][0], 0]], axis=1).max()
                    for c in clouds.values()) * 1000.0
        step = args.voxel / r_max                  # rad: tip displacement of about one voxel
        axes = [np.arange(r[0], r[1] + step / 2, step) for _, _, r in winfo]
        n_poses = int(np.prod([len(x) for x in axes]))
        print(f"All digits + wrist: {n_poses} wrist poses (step {np.degrees(step):.2f} deg)...")
        local = {}                                 # digit voxel centres in the carrier frame
        hand.set_pose({})
        mujoco.mj_kinematics(m, d)
        for name, dg in DIGITS.items():
            cb = digit_carrier(m, dg["acts"])
            c_world = hand.origin + (grids[name].centers(closing) / 1000.0) @ hand.R
            local[name] = (cb, (c_world - d.xpos[cb]) @ d.xmat[cb].reshape(3, 3))
        reach = r_max + 20
        centre = hand.to_hand(d.xanchor[m.actuator_trnid[winfo[0][0], 0]][None])[0] * 1000.0
        gw = Grid(args.voxel, centre - reach, centre + reach)
        sample_pts = []
        grid_q = np.meshgrid(*axes, indexing="ij")
        wadrs = [a for _, a, _ in winfo]
        for k, q in enumerate(zip(*[g.ravel() for g in grid_q])):
            hand.set_q(wadrs, q)
            mujoco.mj_kinematics(m, d)
            for name, (cb, loc) in local.items():
                w = d.xpos[cb] + loc @ d.xmat[cb].reshape(3, 3).T
                p = hand.to_hand(w) * 1000.0
                gw.add(p)
                if k % 50 == 0:
                    sample_pts.append(p[::20])
        sp = np.vstack(sample_pts)
        row("All digits + wrist", gw, sp, n_poses, n_poses)

    # ---- report
    label = "volume" if closing else "volume*"
    print(f"\nVoxel size {args.voxel:g} mm; volumes in cm^3 (1 cm^3 = 1000 mm^3)")
    print(f"{'':28s} {label:>9s} {'(50%)':>8s} {'raw':>8s} {'hull':>9s} {'extent x, y, z (mm)':>22s}")
    for r in rows:
        e = ", ".join(f"{v:.0f}" for v in r["ext"])
        v50 = "" if np.isnan(r["vol50"]) else f"{r['vol50']:.2f}"
        raw = "" if np.isnan(r["raw_cm3"]) else f"{r['raw_cm3']:.2f}"
        hull = "" if np.isnan(r["hull_cm3"]) else f"{r['hull_cm3']:.2f}"
        print(f"{r['name']:28s} {r['vol_cm3']:9.2f} {v50:>8s} {raw:>8s} {hull:>9s} {e:>22s}")
        if not np.isnan(r["vol50"]) and r["vol50"] > 0 and r["vol_cm3"] / r["vol50"] > 1.03:
            print(f"  note: volume grew {100 * (r['vol_cm3'] / r['vol50'] - 1):.1f}% from 50% to 100% "
                  f"of the samples; consider more --samples")
    print("volume: voxels occupied after closing (gap filling); (50%): same, with half of the samples;"
          "\nraw: voxels occupied by the samples alone; hull: convex hull (overestimates)")

    with open(os.path.join(args.out, "workspace_volumes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "volume_cm3", "volume_half_samples_cm3", "raw_voxel_volume_cm3",
                    "convex_hull_cm3", "extent_x_mm", "extent_y_mm", "extent_z_mm",
                    "valid_poses", "samples", "voxel_mm", "gap_filling"])
        for r in rows:
            w.writerow([r["name"], f"{r['vol_cm3']:.3f}", f"{r['vol50']:.3f}", f"{r['raw_cm3']:.3f}",
                        f"{r['hull_cm3']:.3f}", *[f"{v:.1f}" for v in r["ext"]],
                        r["valid"], r["samples"], args.voxel, closing])
    np.savez_compressed(os.path.join(args.out, "workspace_points.npz"),
                        **{k: v[1] for k, v in clouds.items()})
    print(f"\nSaved {args.out}/workspace_volumes.csv and workspace_points.npz (points in mm, hand frame)")
    if args.plot:
        plot_clouds({k: v[1] for k, v in clouds.items()}, os.path.join(args.out, "workspace_projections.pdf"))


def plot_clouds(clouds, path, max_points=60000):
    """Three orthogonal projections of the fingertip clouds (hand frame, mm).
    Points are subsampled and rasterized so that the PDF stays small."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping the projections")
        return
    views = [(0, 1, "x, distal", "y, ulnar"), (0, 2, "x, distal", "z, palmar"), (1, 2, "y, ulnar", "z, palmar")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    rng = np.random.default_rng(0)
    for ax, (i, j, li, lj) in zip(axes, views):
        for name, p in clouds.items():
            sel = p if len(p) <= max_points else p[rng.choice(len(p), max_points, replace=False)]
            ax.scatter(sel[:, i], sel[:, j], s=0.3, label=name, alpha=0.5, rasterized=True)
        ax.set_xlabel(f"{li} (mm)")
        ax.set_ylabel(f"{lj} (mm)")
        ax.set_aspect("equal")
    axes[0].legend(markerscale=15, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=300)
    print("Saved", path, "and .png")


def run_post(args):
    """Shared workspaces (thumb and each finger) and projections from a saved points file."""
    data = np.load(args.npz)
    clouds = {k: data[k] for k in DIGITS if k in data}
    allp = np.vstack(list(clouds.values()))
    g0 = grid_for(allp, args.voxel)
    occ = {}
    for name, p in clouds.items():
        g = Grid(args.voxel, [0, 0, 0], [1, 1, 1])
        g.lo, g.shape, g.occ = g0.lo, g0.shape, np.zeros(g0.shape, dtype=bool)
        g.add(p)
        occ[name] = g.closed()
    out = os.path.dirname(os.path.abspath(args.npz))
    rows = []
    print(f"Voxel size {args.voxel:g} mm, wrist neutral")
    print(f"{'':28s} {'volume (cm^3)':>14s} {'extent x, y, z (mm)':>22s}")
    for name in [n for n in clouds if n != "Thumb"]:
        both = occ["Thumb"] & occ[name]
        n = int(both.sum())
        ext = np.zeros(3)
        if n:
            idx = np.argwhere(both)
            ext = (idx.max(axis=0) - idx.min(axis=0) + 1) * args.voxel
        rows.append((f"Thumb and {name} (shared)", n * args.voxel**3 / 1000, ext))
        print(f"{rows[-1][0]:28s} {rows[-1][1]:14.2f} {', '.join(f'{v:.0f}' for v in ext):>22s}")
    with open(os.path.join(out, "workspace_shared.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "volume_cm3", "extent_x_mm", "extent_y_mm", "extent_z_mm", "voxel_mm"])
        for name, v, e in rows:
            w.writerow([name, f"{v:.3f}", *[f"{x:.1f}" for x in e], args.voxel])
    print(f"Saved {out}/workspace_shared.csv")
    if args.plot:
        plot_clouds(clouds, os.path.join(out, "workspace_projections.pdf"))


# ------------------------------------------------------------------ ghost renders
def lim(hand, act, f):
    """Joint value at fraction f of the actuator's control range (0 = lower, 1 = upper)."""
    _, _, r = hand.act(act)
    return r[0] + f * (r[1] - r[0])


def flexed(hand, f, fingers=("Index", "Middle", "Ring", "Pinky")):
    """Fingers flexed by fraction f of their range (flexion is towards the lower limit)."""
    v = {}
    for fn in fingers:
        for j in ("pitch", "tip"):
            a = f"{fn}_{j}_act"
            v[a] = (1 - f) * min(0.0, lim(hand, a, 1)) + f * lim(hand, a, 0)
    return v


def figure_set(hand, wrist, a_ref, a_neutral, a_other):
    """name -> (view, [(pose, opacity), ...]). Each figure shows one limit of a motion
    fully opaque (reference), the neutral pose as the faintest ghost and the opposite
    limit as an intermediate ghost."""
    F = ("Index", "Middle", "Ring", "Pinky")
    wp, wy = "Wrist_lower_pitch_act", "Wrist_upper_yaw_act"
    T = ["thumb_yaw_act", "thumb_roll_act", "thumb_pitch_act", "Thumb_tip_act"]
    yaw = lambda f: {f"{x}_yaw_act": lim(hand, f"{x}_yaw_act", f) for x in F}
    thumb = lambda y, p: {T[0]: lim(hand, T[0], y), T[2]: lim(hand, T[2], p)}
    figs = {
        "wrist_pitch": ("side", [({wp: lim(hand, wp, 1)}, a_ref), ({}, a_neutral),
                                 ({wp: lim(hand, wp, 0)}, a_other)]),
        "wrist_yaw": ("palm", [({wy: lim(hand, wy, 1)}, a_ref), ({}, a_neutral),
                               ({wy: lim(hand, wy, 0)}, a_other)]),
        "finger_flexion": ("side", [({}, a_ref), (flexed(hand, 0.5), a_neutral),
                                    (flexed(hand, 1.0), a_other)]),
        "finger_yaw": ("palm", [(yaw(1), a_ref), ({}, a_neutral), (yaw(0), a_other)]),
        "thumb": ("palm", [(thumb(1, 0), a_ref), ({}, a_neutral), (thumb(0, 1), a_other)]),
    }
    if "Wrist_upper_pitch_3_act" in wrist:
        w3 = "Wrist_upper_pitch_3_act"
        figs["wrist_pitch"] = ("side", [({wp: lim(hand, wp, 1), w3: lim(hand, w3, 1)}, a_ref),
                                        ({}, a_neutral),
                                        ({wp: lim(hand, wp, 0), w3: lim(hand, w3, 0)}, a_other)])
    return figs


def camera(hand, view, distance):
    m, d = hand.m, hand.d
    hand.set_pose({})
    mujoco.mj_kinematics(m, d)
    root = m.body("Wrist_lower").id
    ids = [b for b in range(m.nbody) if b == root or m.body_parentid[b] >= root and _under(m, b, root)]
    cam = mujoco.MjvCamera()
    cam.lookat[:] = d.xpos[ids].mean(axis=0)
    x, y, z = hand.R
    look = {"palm": -z, "side": -y, "back": z, "top": -x}[view]   # direction the camera looks in
    cam.azimuth = np.degrees(np.arctan2(look[1], look[0]))
    cam.elevation = np.degrees(np.arcsin(np.clip(look[2], -0.999, 0.999)))
    cam.distance = distance
    return cam


def _under(m, b, root):
    while b > 0:
        if b == root:
            return True
        b = m.body_parentid[b]
    return False


def render_layer(hand, r, cam, opt, pose):
    """Render one pose on its own: colour, depth, and the mask of the hand's pixels."""
    m, d = hand.m, hand.d
    hand.set_pose(pose)
    mujoco.mj_kinematics(m, d)
    r.update_scene(d, camera=cam, scene_option=opt)
    rgb = r.render().astype(float)
    r.enable_depth_rendering()
    r.update_scene(d, camera=cam, scene_option=opt)
    depth = r.render().copy()
    r.disable_depth_rendering()
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=cam, scene_option=opt)
    seg = r.render()
    r.disable_segmentation_rendering()
    ids, types = seg[..., 0], seg[..., 1]
    is_geom = (types == mujoco.mjtObj.mjOBJ_GEOM) & (ids >= 0)
    body = np.where(is_geom, m.geom_bodyid[np.clip(ids, 0, m.ngeom - 1)], 0)
    return rgb, depth, is_geom & (body != 0)            # the floor (world body) is not part of the hand


def run_ghosts(args):
    """Each pose is rendered separately as a solid image and the images are then
    blended, so that a ghost is a uniformly transparent copy of the whole hand
    (its internal parts are not revealed). The fully opaque reference pose hides
    the ghosts behind it; ghosts in front of it are blended over it."""
    m = load_model(args.xml)
    hand = Hand(m)
    os.makedirs(args.out, exist_ok=True)
    w, h = args.width, args.height
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, w)
    m.vis.global_.offheight = max(m.vis.global_.offheight, h)
    if not args.floor:
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                m.geom_rgba[g, 3] = 0.0
    opt = mujoco.MjvOption()                     # default groups: targets (group 5) hidden
    a_ref, a_neu, a_oth = args.alphas
    figs = figure_set(hand, args.wrist, a_ref, a_neu, a_oth)
    custom = []
    if args.poses:                               # custom figures, angles in degrees
        import json
        deg = lambda v: {k: np.radians(x) for k, x in v.items()}
        with open(args.poses) as f:
            for name, fg in json.load(f).items():
                figs[name] = (fg.get("view", "palm"),
                              [(deg(l.get("pose", {})), l.get("alpha", 1.0)) for l in fg["layers"]])
                custom.append(name)
    chosen = args.figures or custom or list(figs)
    from PIL import Image
    with mujoco.Renderer(m, h, w) as r:
        for name in chosen:
            view, layers = figs[name]
            cam = camera(hand, args.view or view, args.distance)
            rendered = [(render_layer(hand, r, cam, opt, pose), a) for pose, a in layers]
            # background: any layer's pixels outside the hand
            out = rendered[0][0][0].copy()
            hand_any = np.zeros((h, w), bool)
            for (rgb, depth, mask), a in rendered:
                hand_any |= mask
            bg = np.median(rendered[0][0][0][~hand_any], axis=0) if (~hand_any).any() else np.zeros(3)
            out[hand_any] = bg
            # opaque layers first, then ghosts from the most to the least opaque
            ref = [x for x in rendered if x[1] >= 1.0]
            ghosts = sorted([x for x in rendered if x[1] < 1.0], key=lambda x: -x[1])
            ref_depth = np.full((h, w), np.inf)
            for (rgb, depth, mask), a in ref:
                front = mask & (depth < ref_depth)
                out[front] = rgb[front]
                ref_depth[front] = depth[front]
            for (rgb, depth, mask), a in ghosts:
                vis = mask & (depth < ref_depth - 1e-4)     # hidden behind the opaque pose
                out[vis] = a * rgb[vis] + (1 - a) * out[vis]
            path = os.path.join(args.out, f"ghost_{name}.png")
            Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(path)
            print("Saved", path)


def run_compose(args):
    """Crop the empty margins of each render and place them side by side, labelled."""
    from PIL import Image, ImageDraw, ImageFont
    crops = []
    for path in args.images:
        im = Image.open(path).convert("RGB")
        a = np.asarray(im).astype(int)
        bg = a[0, 0]
        ys, xs = np.where(np.abs(a - bg).sum(axis=2) > 30)
        if len(xs):
            p = args.pad
            im = im.crop((max(xs.min() - p, 0), max(ys.min() - p, 0),
                          min(xs.max() + p, im.width), min(ys.max() + p, im.height)))
        crops.append(im)
    H = max(c.height for c in crops)
    crops = [c.resize((round(c.width * H / c.height), H), Image.LANCZOS) for c in crops]
    W = sum(c.width for c in crops) + args.gap * (len(crops) - 1)
    canvas = Image.new("RGB", (W, H), "white")
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", int(H * 0.045))
    except OSError:
        font = ImageFont.load_default()
    x = 0
    for i, c in enumerate(crops):
        canvas.paste(c, (x, 0))
        if not args.no_labels:
            ImageDraw.Draw(canvas).text((x + int(H * 0.03), int(H * 0.025)), f"({chr(97 + i)})",
                                        font=font, fill="white")
        x += c.width + args.gap
    canvas.save(args.output, resolution=300) if args.output.lower().endswith(".pdf") \
        else canvas.save(args.output, dpi=(300, 300))
    print("Saved", args.output)


def main():
    ap = argparse.ArgumentParser(description=" ".join(l.strip() for l in __doc__.split("\n")[1:3]),
                                 epilog="Run 'python workspace.py <command> -h' for the options of each command.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    helps = {"volume": "sample the digits and measure the workspace volumes",
             "ghosts": "render the motions with transparent ghost poses"}
    for c in ("volume", "ghosts"):
        p = sub.add_parser(c, help=helps[c])
        p.add_argument("xml")
        p.add_argument("--out", default="workspace")
        p.add_argument("--wrist", nargs="+", default=DEFAULT_WRIST, help="wrist actuators")
        if c == "volume":
            p.add_argument("--samples", type=int, default=200000, help="poses per finger")
            p.add_argument("--thumb-samples", type=int, default=1600000,
                           help="poses for the thumb (4 actuators: needs more samples)")
            p.add_argument("--no-wrist", action="store_true", help="skip the row with the wrist moving")
            p.add_argument("--voxel", type=float, default=2.0, help="voxel edge (mm)")
            p.add_argument("--pen-tol", type=float, default=0.0005,
                           help="max penetration between links (m) for a pose to count")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--plot", action="store_true", help="save point-cloud projections (matplotlib)")
        else:
            p.add_argument("--figures", nargs="+", help="subset of: wrist_pitch wrist_yaw "
                                                        "finger_flexion finger_yaw thumb")
            p.add_argument("--view", choices=["palm", "side", "back", "top"], help="override the view")
            p.add_argument("--poses", help="JSON file with custom figures (angles in degrees), e.g. "
                                           '{"index_curl": {"view": "side", "layers": ['
                                           '{"pose": {}, "alpha": 1.0}, '
                                           '{"pose": {"Index_pitch_act": -40, "Index_tip_act": -40}, "alpha": 0.2}, '
                                           '{"pose": {"Index_pitch_act": -80, "Index_tip_act": -80}, "alpha": 0.5}]}}')
            p.add_argument("--alphas", nargs=3, type=float, default=[1.0, 0.2, 0.5],
                           metavar=("REF", "NEUTRAL", "OTHER"),
                           help="opacity of the reference limit, the neutral pose and the opposite limit")
            p.add_argument("--floor", action="store_true", help="show the floor (hidden by default)")
            p.add_argument("--distance", type=float, default=0.45, help="camera distance (m)")
            p.add_argument("--width", type=int, default=1600)
            p.add_argument("--height", type=int, default=1200)
    p = sub.add_parser("compose", help="combine renders side by side, labelled (a), (b), ...")
    p.add_argument("images", nargs="+")
    p.add_argument("-o", "--output", default="workspace_ghosts.pdf", help=".pdf or .png")
    p.add_argument("--pad", type=int, default=30, help="margin kept around the hand (px)")
    p.add_argument("--gap", type=int, default=20, help="white gap between panels (px)")
    p.add_argument("--no-labels", action="store_true")
    p = sub.add_parser("post", help="shared workspaces and projections from a saved points file")
    p.add_argument("npz", help="workspace_points.npz written by the volume command")
    p.add_argument("--voxel", type=float, default=2.0)
    p.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    {"volume": run_volume, "ghosts": run_ghosts, "post": run_post, "compose": run_compose}[args.cmd](args)


if __name__ == "__main__":
    main()
