#!/usr/bin/env python3
"""
check_contacts.py - Find self-collision pairs that need an <exclude> in a MuJoCo model.

Written for the DexHand model (DexHand.xml) after self-collision was enabled, but
it works with any model that has a keyframe 0 in which nothing should touch.

1. Rest pose: lists every contact present in the 'home' keyframe. With the hand
   at rest nothing should touch, so any pair listed here is a structural overlap
   (usually caused by MuJoCo using the convex hull of each collision mesh).
2. Random sweep: samples random joint configurations (respecting the joint
   ranges and the equality couplings) and reports how often each body pair is in
   contact. Pairs in contact in nearly every sample are also structural overlaps.

Usage:
    python check_contacts.py DexHand.xml
    python check_contacts.py DexHand.xml --samples 2000 --threshold 0.9

Copy the suggested <exclude body1=... body2=.../> lines you accept into the
<contact> section of the model and run the script again: the rest pose should
then report 0 self-contact pairs.
"""
import argparse
from collections import Counter

import mujoco
import numpy as np


def body_pair(model, c):
    b1 = model.body(model.geom_bodyid[c.geom1]).name
    b2 = model.body(model.geom_bodyid[c.geom2]).name
    return tuple(sorted((b1, b2)))


def contacts(model, data, skip_world=True):
    """Body pairs in contact, with the deepest penetration of each pair.
    Contacts with geoms of the world body (e.g. the floor) are skipped."""
    pairs = {}
    for i in range(data.ncon):
        c = data.contact[i]
        if skip_world and 0 in (model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]):
            continue
        pr = body_pair(model, c)
        pairs[pr] = min(pairs.get(pr, np.inf), c.dist)   # most negative = deepest penetration
    return pairs


def apply_equalities(model, q):
    """Enforce joint equality constraints on a qpos vector (y = y0 + a0 + a1 (x - x0) + ...)."""
    for e in range(model.neq):
        if model.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        j1, j2 = model.eq_obj1id[e], model.eq_obj2id[e]
        a = model.eq_data[e, :5]
        y0 = model.qpos0[model.jnt_qposadr[j1]]
        if j2 < 0:
            q[model.jnt_qposadr[j1]] = y0 + a[0]
        else:
            x = q[model.jnt_qposadr[j2]] - model.qpos0[model.jnt_qposadr[j2]]
            q[model.jnt_qposadr[j1]] = y0 + a[0] + a[1] * x + a[2] * x**2 + a[3] * x**3 + a[4] * x**4
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--threshold", type=float, default=0.9,
                    help="report pairs in contact in more than this fraction of samples")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)

    # ---- 1. rest pose
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    rest = contacts(model, data)
    print(f"Rest pose ('home' keyframe): {len(rest)} self-contact pair(s)")
    for (b1, b2), d in sorted(rest.items()):
        print(f"  {b1:18s} <-> {b2:18s}  penetration {-d * 1000:6.2f} mm")

    # ---- 2. random sweep
    rng = np.random.default_rng(0)
    lo, hi = model.jnt_range[:, 0], model.jnt_range[:, 1]
    counts = Counter()
    for _ in range(args.samples):
        q = model.qpos0.copy()
        for j in range(model.njnt):
            if model.jnt_limited[j]:
                q[model.jnt_qposadr[j]] = rng.uniform(lo[j], hi[j])
        data.qpos[:] = apply_equalities(model, q)
        mujoco.mj_forward(model, data)
        counts.update(contacts(model, data).keys())

    print(f"\nRandom sweep ({args.samples} samples): pairs in contact in "
          f"> {args.threshold:.0%} of samples (likely structural overlaps)")
    frequent = [(pr, n) for pr, n in counts.most_common() if n / args.samples > args.threshold]
    for (b1, b2), n in frequent:
        print(f"  {b1:18s} <-> {b2:18s}  {n / args.samples:6.1%}")

    candidates = sorted(set(rest) | {pr for pr, _ in frequent})
    if candidates:
        print("\nSuggested <exclude> lines (review each one before adding):")
        for b1, b2 in candidates:
            print(f'    <exclude body1="{b1}" body2="{b2}" />')
    else:
        print("\nNo structural overlaps found.")

    print("\nAll pairs seen in the sweep (for reference):")
    for (b1, b2), n in counts.most_common():
        print(f"  {b1:18s} <-> {b2:18s}  {n / args.samples:6.1%}")


if __name__ == "__main__":
    main()
