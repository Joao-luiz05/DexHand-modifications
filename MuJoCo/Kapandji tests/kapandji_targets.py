#!/usr/bin/env python3
"""
kapandji_targets.py - Place the ten Kapandji target points on the DexHand model.

For each landmark of the Kapandji test, a reference point is taken at a fixed
fraction of the corresponding segment (between joint axes) together with an
outward direction (palmar or radial). A ray is cast from 30 mm outside the hand
along that direction and the target is placed where it meets the collision
geometry of the segment. The ray is marched with mj_geomDistance against a tiny
probe sphere, so every target lies on exactly the surface MuJoCo uses for
contacts (the convex hull of each collision mesh).

The output model is a copy of the input with these additions:
  - site  "kapandji_N"         (N = 1..10, group 5, red)  the target point
  - geom  "kapandji_N_marker"  (0.5 mm sphere, group 5, no contacts, no mass)
                               used to measure the thumb-to-target distance
  - site  "thumb_end"          (group 5) distal end of the thumb, used to classify
                               which face of the thumb touches a target
  - site  "thumb_pad"          (group 5, green) pad of the thumb, visual reference only
  - with --debug: sites "*_ray" (group 4, blue) 10 mm outside each target, along the ray

Before the targets are placed, a sanity check prints the angle between the palmar
directions of the phalanges of each digit (values should be close to 0 deg).

Usage:
    python kapandji_targets.py DexHand.xml -o DexHand_kapandji.xml [--site-size 0.003] [--debug]
Then check the targets in the viewer (enable site group 5: Shift+5, or the
'Group enable' section of the left panel).
"""
import argparse
import os
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

PROBE_R = 1e-4      # probe sphere radius (m)
RAY_START = 0.03    # rays start this far outside the surface (m)


# ------------------------------------------------------------------ geometry
def unit(v):
    return v / np.linalg.norm(v)


def perp(v, axis):
    """Component of v perpendicular to axis, normalized."""
    a = unit(axis)
    return unit(v - np.dot(v, a) * a)


class Hand:
    def __init__(self, model, data):
        self.m, self.d = model, data

    def anchor(self, joint):
        return self.d.xanchor[self.m.joint(joint).id].copy()

    def axis(self, joint):
        return self.d.xaxis[self.m.joint(joint).id].copy()

    def site(self, name):
        return self.d.site_xpos[self.m.site(name).id].copy()

    def fingertip_end(self, finger):
        """Distal end of a finger: the vertex of the distal phalanx's collision mesh
        farthest from the DIP joint, measured in the plane of flexion."""
        m, d = self.m, self.d
        b = m.body(f"{finger}_tip").id
        a, p = unit(self.axis(f"{finger}_tip")), self.anchor(f"{finger}_tip")
        best, end = -1.0, None
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue                                   # collision meshes only
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
            r = w - p
            r -= np.outer(r @ a, a)                        # project onto the flexion plane
            i = np.argmax(np.linalg.norm(r, axis=1))
            if np.linalg.norm(r[i]) > best:
                best, end = np.linalg.norm(r[i]), w[i].copy()
        if end is None:
            raise SystemExit(f"{finger}_tip has no collision mesh")
        return end

    def center_on_pad(self, finger, p0, slab=0.002):
        """Move p0 sideways (along the DIP axis) to the middle of the fingertip's width,
        measured on the collision mesh in a 2 mm slab around p0."""
        m, d = self.m, self.d
        b = m.body(f"{finger}_tip").id
        a = unit(self.axis(f"{finger}_tip"))
        dip = self.anchor(f"{finger}_tip")
        u = unit(self.fingertip_end(finger) - dip)          # along the distal phalanx
        s0 = np.dot(p0 - dip, u)
        lat = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            w = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T - dip
            sel = np.abs(w @ u - s0) < slab
            lat.extend(w[sel] @ a)
        if len(lat) < 2:
            return p0                                      # too few vertices: leave as is
        centre = (min(lat) + max(lat)) / 2
        return p0 + (centre - np.dot(p0 - dip, a)) * a

    def palmar(self, joint, distal_point):
        """Palmar direction of the segment moved by a flexion joint.

        Flexion is the negative direction of these joints (range -80 deg to +10 deg),
        so a point at r from the joint moves along -(axis x r) when the joint flexes;
        the palmar side faces that direction.
        """
        r = distal_point - self.anchor(joint)
        return perp(-np.cross(self.axis(joint), r), r)


# Positions along each segment (fraction of the segment length from its proximal joint)
PAD = 0.75        # fingertip pulp, along the distal phalanx
DIP_CREASE = 0.10 # along the distal phalanx
PIP_CREASE = 0.15 # along the middle phalanx
MCP_CREASE = 0.25 # palmar digital crease, along the proximal phalanx
PALM_OFFSET = 0.008  # distal palmar crease: this far proximal to the little finger MCP (m)


def target_specs(h):
    """(score, body, start point on/near the surface, outward direction, description)."""
    F = {}
    for f in ("Index", "Middle", "Ring", "Pinky"):
        F[f] = dict(mcp=h.anchor(f"{f}_pitch"), pip=h.anchor(f"{f}_knuckle"),
                    dip=h.anchor(f"{f}_tip"), end=h.fingertip_end(f))
    I, P = F["Index"], F["Pinky"]

    # radial side of the index: away from the middle finger, perpendicular to the phalanx
    radial_plp = perp(I["mcp"] - F["Middle"]["mcp"], I["pip"] - I["mcp"])
    radial_mlp = perp(I["mcp"] - F["Middle"]["mcp"], I["dip"] - I["pip"])
    lerp = lambda p, q, t: p + t * (q - p)

    specs = [
        (1, "Index_plp", lerp(I["mcp"], I["pip"], 0.5), radial_plp,
         "radial side of the proximal phalanx of the index finger"),
        (2, "Index_mlp", lerp(I["pip"], I["dip"], 0.5), radial_mlp,
         "radial side of the middle phalanx of the index finger"),
    ]
    for score, f in zip((3, 4, 5, 6), ("Index", "Middle", "Ring", "Pinky")):
        g = F[f]
        pad = h.center_on_pad(f, lerp(g["dip"], g["end"], PAD))   # centred across the fingertip
        specs.append((score, f"{f}_tip", pad, h.palmar(f"{f}_tip", g["end"]),
                      f"tip (pulp) of the {f.lower()} finger"))
    specs += [
        (7, "Pinky_tip", lerp(P["dip"], P["end"], DIP_CREASE),
         h.palmar("Pinky_tip", P["end"]), "DIP joint crease of the little finger"),
        (8, "Pinky_mlp", lerp(P["pip"], P["dip"], PIP_CREASE),
         h.palmar("Pinky_knuckle", P["dip"]), "PIP joint crease of the little finger"),
        (9, "Pinky_plp", lerp(P["mcp"], P["pip"], MCP_CREASE),
         h.palmar("Pinky_pitch", P["pip"]), "MCP (palmar digital) crease of the little finger"),
        (10, "Pinky_bulk", P["mcp"] - PALM_OFFSET * unit(P["pip"] - P["mcp"]),
         h.palmar("Pinky_pitch", P["pip"]), "distal palmar crease (ulnar end)"),
    ]
    # The pad of the thumb's distal phalanx, placed exactly like the fingertip targets
    # (drawn as a visual reference; the tests do not use it).
    t_dip, t_end = h.anchor("Thumb_tip"), h.fingertip_end("Thumb")
    specs.append(("pad", "Thumb_tip", h.center_on_pad("Thumb", lerp(t_dip, t_end, PAD)),
                  h.palmar("Thumb_tip", t_end), "pad (pulp) of the thumb (visual reference)"))
    return specs


def check_palmar(h):
    """Sanity check: in the extended pose, the palmar directions of the three
    phalanges of each finger should agree (angles close to 0 deg)."""
    print("Palmar-direction check (angle to the proximal phalanx's palmar direction):")
    for f in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
        j1 = "thumb_pitch" if f == "Thumb" else f"{f}_pitch"
        mcp, pip, dip = h.anchor(j1), h.anchor(f"{f}_knuckle"), h.anchor(f"{f}_tip")
        n1 = h.palmar(j1, pip)
        n2 = h.palmar(f"{f}_knuckle", dip)
        n3 = h.palmar(f"{f}_tip", h.fingertip_end(f))
        ang = lambda u, v: np.degrees(np.arccos(np.clip(np.dot(u, v), -1, 1)))
        print(f"  {f:7s} middle phalanx {ang(n1, n2):6.1f} deg   distal phalanx {ang(n1, n3):6.1f} deg")
    print("  (values near 180 deg would mean a flipped flexion sign for that joint)\n")


# ------------------------------------------------------------------ ray marching
def collision_geoms(m, body):
    b = m.body(body).id
    return [g for g in range(m.ngeom)
            if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]


def march(m, d, probe_geom, probe_mocap, geom, start, direction, max_len):
    """Sphere-trace from `start` along `direction` until the probe touches `geom`.
    Returns the travelled length, or None if the ray misses."""
    t, fromto = 0.0, np.zeros(6)
    for _ in range(200):
        d.mocap_pos[probe_mocap] = start + t * direction
        mujoco.mj_kinematics(m, d)
        dist = mujoco.mj_geomDistance(m, d, probe_geom, geom, 0.1, fromto)
        if dist < 1e-5:
            return t
        t += dist
        if t > max_len:
            return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--site-size", type=float, default=0.0025,
                    help="radius of the red target sites in metres (visual only; default 2.5 mm)")
    ap.add_argument("--debug", action="store_true",
                    help="also add blue sites (group 4) 10 mm outside each target, along the ray")
    args = ap.parse_args()
    out = args.output or os.path.splitext(args.xml)[0] + "_kapandji.xml"

    # Temporary copy of the model with a mocap probe sphere, saved next to the
    # original so that the relative mesh directory still resolves.
    tree = ET.parse(args.xml)
    root = tree.getroot()
    world = root.find("worldbody")
    probe = ET.SubElement(world, "body", {"name": "_probe", "mocap": "true", "pos": "0 0 -1"})
    ET.SubElement(probe, "geom", {"name": "_probe", "type": "sphere", "size": str(PROBE_R),
                                  "contype": "0", "conaffinity": "0", "density": "0"})
    fd, tmp = tempfile.mkstemp(suffix=".xml", dir=os.path.dirname(os.path.abspath(args.xml)))
    os.close(fd)
    try:
        tree.write(tmp)
        m = mujoco.MjModel.from_xml_path(tmp)
    finally:
        os.remove(tmp)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)        # 'home' pose: fingers extended
    mujoco.mj_forward(m, d)
    probe_geom = m.geom("_probe").id
    probe_mocap = m.body_mocapid[m.body("_probe").id]

    h = Hand(m, d)
    check_palmar(h)
    placed = []
    for score, body, p0, n, desc in target_specs(h):
        start = p0 + RAY_START * n
        best = None
        for g in collision_geoms(m, body):
            t = march(m, d, probe_geom, probe_mocap, g, start, -n, 2 * RAY_START)
            if t is not None and (best is None or t < best):
                best = t
        if best is not None:
            hit = start - (best + PROBE_R) * n             # point on the surface
            depth = RAY_START - best - PROBE_R             # >0: surface lies beyond p0
        else:
            # Ray missed: fall back to the point of the body closest to p0.
            d.mocap_pos[probe_mocap] = p0
            mujoco.mj_kinematics(m, d)
            fromto, dmin = np.zeros(6), np.inf
            for g in collision_geoms(m, body):
                ft = np.zeros(6)
                dist = mujoco.mj_geomDistance(m, d, probe_geom, g, 0.1, ft)
                if dist < dmin:
                    dmin, fromto = dist, ft
            hit = fromto[3:].copy()
            depth = np.nan
            print(f"warning: target {score} ({body}): ray missed the body; "
                  f"placed at the closest surface point instead - check it in the viewer")
        bid = m.body(body).id
        local = d.xmat[bid].reshape(3, 3).T @ (hit - d.xpos[bid])
        ray = d.xmat[bid].reshape(3, 3).T @ (p0 + 0.01 * n - d.xpos[bid])   # 10 mm along the outward direction
        placed.append((score, body, local, desc, depth, ray))

    # Distal end of the thumb, used by the test to classify which part of the thumb
    # (pad, side, tip or back) touches each target.
    tb = m.body("Thumb_tip").id
    thumb_end = d.xmat[tb].reshape(3, 3).T @ (h.fingertip_end("Thumb") - d.xpos[tb])

    # Write the output model with the target sites and marker geoms.
    tree = ET.parse(args.xml)
    root = tree.getroot()
    bodies = {b.get("name"): b for b in root.iter("body")}
    pos = lambda v: " ".join(f"{x:.6g}" for x in v)
    for score, body, local, desc, _, ray in placed:
        b = bodies[body]
        name = "thumb_pad" if score == "pad" else f"kapandji_{score}"
        color = "0 0.8 0.2" if score == "pad" else "1 0 0"
        b.append(ET.Comment(f" Kapandji {score}: {desc} "))
        ET.SubElement(b, "site", {"name": name, "pos": pos(local), "size": f"{args.site_size:g}",
                                  "group": "5", "rgba": f"{color} 1"})
        if score != "pad":
            ET.SubElement(b, "geom", {"name": f"{name}_marker", "type": "sphere",
                                      "size": "0.0005", "pos": pos(local), "group": "5",
                                      "contype": "0", "conaffinity": "0", "density": "0",
                                      "rgba": f"{color} 0.5"})
        if args.debug:   # blue site showing where the ray came from (outward direction)
            ET.SubElement(b, "site", {"name": f"{name}_ray", "pos": pos(ray), "size": "0.0007",
                                      "group": "4", "rgba": "0 0.4 1 1"})
    ET.SubElement(bodies["Thumb_tip"], "site", {"name": "thumb_end", "pos": pos(thumb_end), "size": "0.001",
                                                "group": "5", "rgba": "0 0.8 0.2 1"})
    ET.indent(tree, space="  ")
    tree.write(out, encoding="unicode")

    print(f"Wrote {out}")
    print(f"{'#':>3}  {'body':12s} {'offset from start point (mm)':>28s}  description")
    for score, body, _, desc, depth, _ in placed:
        print(f"{str(score):>3}  {body:12s} {depth * 1000:28.2f}  {desc}")
    print("\nCheck the targets in the viewer: press Shift+5, or tick site group 5 in the "
          "'Group enable' section of the left panel (the green site is the pad of the thumb).")


if __name__ == "__main__":
    main()
