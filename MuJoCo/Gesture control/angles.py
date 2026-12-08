"""Human joint-angle extraction from MediaPipe *world* landmarks.

Written with plain vector maths only (no fitting, no iteration), and every
step is rotation/translation invariant: nothing here depends on where the hand is
in the camera frame.

Palm frame (coordinates of a vector v are  c = R @ v):
    x : toward the thumb side   (index MCP minus pinky MCP, made orthogonal to y)
    y : distal                  (wrist -> middle-finger MCP)
    z : palm side               (chirality * x cross y)

`chirality` is +1 for a right hand (x cross y points out of the palm) and
-1 for a left hand.  Finger flexion is computed from unsigned angles in the
sagittal (y,z) plane and the finger yaw from the x component, so none of the
finger quantities depend on chirality.  Only the thumb needs the sign of z,
and that sign is learned from the hand itself (ChiralityEstimator).

MediaPipe landmark indices:
    0 wrist | 1-4 thumb (CMC, MCP, IP, TIP) | 5-8 index | 9-12 middle
    13-16 ring | 17-20 pinky   (each finger: MCP, PIP, DIP, TIP)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

WRIST = 0
THUMB = (1, 2, 3, 4)
FINGERS = {
    "Index": (5, 6, 7, 8),
    "Middle": (9, 10, 11, 12),
    "Ring": (13, 14, 15, 16),
    "Pinky": (17, 18, 19, 20),
}


def unit(v, eps: float = 1e-9):
    n = np.linalg.norm(v)
    return v / n if n > eps else np.zeros_like(v)


def angle_between(u, v) -> float:
    return float(np.arccos(np.clip(np.dot(u, v), -1.0, 1.0)))


def palm_axes(lm):
    """Chirality-independent axes: x (toward thumb), y (distal), n0 = x cross y."""
    y = unit(lm[9] - lm[WRIST])
    xr = lm[5] - lm[17]
    x = unit(xr - xr.dot(y) * y)
    return x, y, np.cross(x, y)


def palm_frame(lm, chirality: int = +1):
    x, y, n0 = palm_axes(lm)
    return np.stack([x, y, chirality * n0])


def _sagittal(c):
    """Drop the lateral (x) component of palm-frame coordinates and renormalise."""
    return unit(np.array([0.0, c[1], c[2]]))


@dataclass
class FingerFeatures:
    mcp: float      # MCP flexion, rad, unsigned, sagittal plane
    pip: float      # PIP flexion
    dip: float      # DIP flexion
    lat: float      # lateral angle of the proximal phalanx in the palm plane, + toward thumb
    planar: float   # length of that bone's projection on the palm plane (1 = flat, 0 = pointing out of plane)


@dataclass
class HandFeatures:
    R: np.ndarray
    fingers: Dict[str, FingerFeatures]
    thumb_a: np.ndarray   # thumb metacarpal direction (CMC -> MCP), palm coords
    thumb_b: np.ndarray   # proximal phalanx direction (MCP -> IP)
    thumb_c: np.ndarray   # distal phalanx direction   (IP -> TIP)
    thumb_ip: float       # IP flexion, rad, unsigned


def extract(lm, chirality: int = +1) -> HandFeatures:
    """lm: (21,3) world landmarks in metres. Returns palm-frame joint features."""
    lm = np.asarray(lm, float)
    R = palm_frame(lm, chirality)
    fingers = {}
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        meta = R @ unit(lm[mcp] - lm[WRIST])
        prox = R @ unit(lm[pip] - lm[mcp])
        mid = R @ unit(lm[dip] - lm[pip])
        dist = R @ unit(lm[tip] - lm[dip])
        fingers[name] = FingerFeatures(
            mcp=angle_between(_sagittal(meta), _sagittal(prox)),
            pip=angle_between(_sagittal(prox), _sagittal(mid)),
            dip=angle_between(_sagittal(mid), _sagittal(dist)),
            lat=float(np.arctan2(prox[0], prox[1])),
            planar=float(np.hypot(prox[0], prox[1])),
        )
    a = R @ unit(lm[THUMB[1]] - lm[THUMB[0]])
    b = R @ unit(lm[THUMB[2]] - lm[THUMB[1]])
    c = R @ unit(lm[THUMB[3]] - lm[THUMB[2]])
    return HandFeatures(R, fingers, a, b, c, angle_between(b, c))


class ChiralityEstimator:
    """Learns which side of the hand is the palm.

    Curling fingers move their tips toward the palm, so while at least one
    finger is strongly curled the sign of (tip - MCP) . (x cross y) tells
    which way n0 points.  Evidence is leaky-integrated and the sign only
    changes when it clearly crosses +/- `threshold`, so an open hand keeps
    the previous (or the declared) chirality.
    """

    def __init__(self, initial: int = +1, threshold: float = 1.5, leak: float = 0.9,
                 curl_min: float = np.radians(70.0)):
        self.chirality = int(initial)
        self.evidence = 0.0
        self.threshold, self.leak, self.curl_min = threshold, leak, curl_min

    def update(self, lm, feats: HandFeatures) -> int:
        _, _, n0 = palm_axes(np.asarray(lm, float))
        step = 0.0
        for name, (mcp, pip, dip, tip) in FINGERS.items():
            f = feats.fingers[name]
            if f.mcp + f.pip >= self.curl_min:
                step += float(np.dot(unit(lm[tip] - lm[mcp]), n0))
        self.evidence = self.leak * self.evidence + step
        if self.evidence > self.threshold:
            self.chirality = +1
        elif self.evidence < -self.threshold:
            self.chirality = -1
        return self.chirality


# ---------------------------------------------------------------------------
# Joint-angle array: the explicit, fixed-order output of the angle stage.
# Everything the mapper needs, in radians, nothing about the robot.
#
#   per finger (Index, Middle, Ring, Pinky):  mcp, pip, dip  flexion (unsigned, sagittal plane)
#                                             yaw            lateral angle of the proximal bone, + toward the thumb
#   thumb:  cmc_yaw   in-plane angle of the metacarpal from the distal axis, + toward the thumb side
#           cmc_elev  elevation of the metacarpal out of the palm plane, + toward the palm side
#           mcp       angle between metacarpal and proximal phalanx
#           mcp_azim  direction of that bend around the metacarpal (0 = toward the distal axis)
#           ip        angle between proximal and distal phalanx
# `quality` has the same length: 1 everywhere except yaw (length of the proximal bone's projection on the
# palm plane, ~cos of the flexion: the angle is meaningless near 0) and thumb mcp_azim (sin(mcp)).
# ---------------------------------------------------------------------------
FINGER_ORDER = ("Index", "Middle", "Ring", "Pinky")
JOINT_NAMES = tuple(f"{f}_{j}" for f in FINGER_ORDER for j in ("mcp", "pip", "dip", "yaw")) + (
    "Thumb_cmc_yaw", "Thumb_cmc_elev", "Thumb_mcp", "Thumb_mcp_azim", "Thumb_ip")
NJ = len(JOINT_NAMES)          # 21
J_THUMB = 4 * len(FINGER_ORDER)


def _azim_basis(a):
    """Orthonormal pair (e1, e2) perpendicular to the unit vector a; e1 points as close as possible to the palm's distal axis."""
    r = np.array([0.0, 1.0, 0.0])
    e1 = unit(r - r.dot(a) * a)
    return e1, np.cross(a, e1)


def joint_array(f: HandFeatures):
    """HandFeatures -> (angles[NJ], quality[NJ]) in radians."""
    ang, qual = np.zeros(NJ), np.ones(NJ)
    for k, name in enumerate(FINGER_ORDER):
        ff = f.fingers[name]
        ang[4 * k:4 * k + 4] = (ff.mcp, ff.pip, ff.dip, ff.lat)
        qual[4 * k + 3] = ff.planar
    a, b = f.thumb_a, f.thumb_b
    mcp = angle_between(a, b)
    e1, e2 = _azim_basis(a)
    bp = b - b.dot(a) * a
    ang[J_THUMB:J_THUMB + 5] = (np.arctan2(a[0], a[1]), np.arcsin(np.clip(a[2], -1.0, 1.0)), mcp,
                                np.arctan2(bp.dot(e2), bp.dot(e1)), f.thumb_ip)
    qual[J_THUMB + 3] = np.sin(mcp)
    return ang, qual


def thumb_dirs_from_angles(ang):
    """Inverse of the thumb part of joint_array: unit vectors (a, b) in the palm frame."""
    yaw, elev, mcp, az = ang[J_THUMB:J_THUMB + 4]
    a = np.array([np.cos(elev) * np.sin(yaw), np.cos(elev) * np.cos(yaw), np.sin(elev)])
    e1, e2 = _azim_basis(a)
    b = np.cos(mcp) * a + np.sin(mcp) * (np.cos(az) * e1 + np.sin(az) * e2)
    return a, b
