"""Synthetic MediaPipe-style hand (21 world landmarks) from joint angles.

Used by the tests (known ground truth) and by `tracker.py --simulate`
(drive the whole pipeline without a camera).

The hand is built in the palm frame (x thumb side, y distal, z palm side),
bending toward +z, then optionally mirrored (left hand) and rotated /
translated into an arbitrary "camera" frame.
"""
from __future__ import annotations

import numpy as np

# right-hand geometry, metres, palm frame, wrist at the origin
_MCP = {"Index": (0.030, 0.092), "Middle": (0.000, 0.095),
        "Ring": (-0.025, 0.090), "Pinky": (-0.048, 0.080)}
_LEN = {"Index": (0.043, 0.025, 0.020), "Middle": (0.047, 0.028, 0.021),
        "Ring": (0.043, 0.026, 0.020), "Pinky": (0.034, 0.020, 0.018)}
_THUMB_CMC = np.array([0.020, 0.030, 0.004])
_THUMB_LEN = (0.045, 0.032, 0.026)
_ORDER = ("Index", "Middle", "Ring", "Pinky")


def _bend(d0, total_flex):
    """Direction after bending by `total_flex` toward +z from planar direction d0."""
    return np.cos(total_flex) * d0 + np.sin(total_flex) * np.array([0.0, 0.0, 1.0])


def make_hand(fingers=None, thumb=None, chirality=+1, rotation=None, translation=None):
    """
    fingers: {name: dict(mcp=, pip=, dip=, lat=)}  radians, flexion toward palm, lat + toward thumb
    thumb:   dict(a=, b=, c=)  unit vectors in the palm frame (metacarpal, proximal, distal)
             or None for a relaxed default
    chirality: +1 right hand, -1 left (geometry mirrored in x)
    rotation: 3x3 matrix applied after construction (camera frame)
    Returns (21,3) float64 landmarks.
    """
    fingers = fingers or {}
    lm = np.zeros((21, 3))
    for k, name in enumerate(_ORDER):
        p = dict(mcp=0.0, pip=0.0, dip=0.0, lat=0.0)
        p.update(fingers.get(name, {}))
        i = 5 + 4 * k
        mx, my = _MCP[name]
        lm[i] = (mx, my, 0.0)
        l1, l2, l3 = _LEN[name]
        d0 = np.array([np.sin(p["lat"]), np.cos(p["lat"]), 0.0])
        lm[i + 1] = lm[i] + l1 * _bend(d0, p["mcp"])
        lm[i + 2] = lm[i + 1] + l2 * _bend(d0, p["mcp"] + p["pip"])
        lm[i + 3] = lm[i + 2] + l3 * _bend(d0, p["mcp"] + p["pip"] + p["dip"])
    if thumb is None:
        a = np.array([0.70, 0.45, 0.55])
        a /= np.linalg.norm(a)
        thumb = dict(a=a, b=a, c=a)
    lm[1] = _THUMB_CMC
    lm[2] = lm[1] + _THUMB_LEN[0] * np.asarray(thumb["a"])
    lm[3] = lm[2] + _THUMB_LEN[1] * np.asarray(thumb["b"])
    lm[4] = lm[3] + _THUMB_LEN[2] * np.asarray(thumb["c"])
    if chirality < 0:
        lm[:, 0] *= -1.0                       # mirror: thumb now on the -x side
    if rotation is not None:
        lm = lm @ np.asarray(rotation).T
    if translation is not None:
        lm = lm + np.asarray(translation)
    return lm


def random_rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q if np.linalg.det(q) > 0 else -q


def rot_about(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def animated_hand(t, chirality=+1, rotation=None):
    """Open/close cycle with a small finger spread and a thumb sweep (for demos)."""
    s = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / 4.0))          # 0..1 every 4 s
    fingers = {}
    for k, name in enumerate(_ORDER):
        phase = np.clip(s * 1.15 - 0.05 * k, 0.0, 1.0)         # slight stagger index -> pinky
        fingers[name] = dict(mcp=np.radians(80) * phase, pip=np.radians(85) * phase,
                             dip=np.radians(50) * phase,
                             lat=np.radians(8.0) * np.sin(2 * np.pi * t / 6.0) * (1.5 - k * 0.5))
    a0 = np.array([0.70, 0.45, 0.55])
    a0 /= np.linalg.norm(a0)
    # Thumb: bone directions interpolated between an "open" and a "closed" thumb. The two key poses were measured
    # from DexHand_patched.xml with forward kinematics (thumb_yaw 10 -> 30 deg, roll 0 -> -30, pitch 0 -> -60,
    # IP knuckle 0 -> -40), so the whole thumb (CMC yaw/roll, MCP pitch and IP) moves, not only the metacarpal.
    # Directions are in the palm frame (x thumb side, y distal, z palm side), right hand.
    open_dirs = np.array([[0.7577, -0.0222, 0.6522], [0.5154, 0.7001, 0.4942], [0.3478, 0.7221, 0.5980]])
    closed_dirs = np.array([[0.8811, -0.0300, 0.4720], [-0.0327, 0.9117, -0.4096], [-0.6969, 0.4706, -0.5411]])
    d = (1.0 - s) * open_dirs + s * closed_dirs
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    thumb = dict(a=d[0], b=d[1], c=d[2])
    return make_hand(fingers, thumb, chirality, rotation)
