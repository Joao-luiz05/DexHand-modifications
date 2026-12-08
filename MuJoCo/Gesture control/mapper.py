"""Stage 2 of the retargeting: joint-angle array -> DexHand actuator targets.

Input is the array produced by angles.joint_array (human joint angles, see angles.py); the only robot knowledge
used here comes from RobotReference (rest offsets measured from the MJCF, thumb table, actuator limits).

Finger channels are plain affine rows, readable with mapping_table():

    actuator            source joint     formula
    F_yaw_act           F_yaw            w * (yaw_gain * yaw - rest_lat)        w = quality weight (0 when the finger points out of the palm plane)
    F_pitch_act         F_mcp            -(mcp) + rest_mcp                      1:1, sign flipped (robot flexion is negative)
    F_tip_act           F_pip, F_dip     -max(pip, dip) + rest_pip              the robot drives PIP and DIP with this one command (tied 1:1),
                                                                                so the more flexed of the two human joints is followed
    Thumb_tip_act       Thumb_ip         -(ip - rest_ip) / 2
    thumb_yaw/roll/pitch  Thumb_cmc_yaw, _elev, _mcp, _mcp_azim   not 1:1: nearest match in a table of robot poses

`rest_*` are the angles the robot already has at command 0 (5 to 10 degrees at the MCP; the PIP's 4 to 9 are not used
under the max(PIP, DIP) policy).
Set Tuning.use_rest_offsets = False for a strict "command = -angle".
The result is clipped to the actuator ranges (= joint ranges in the MJCF).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from angles import FINGER_ORDER, J_THUMB, JOINT_NAMES, thumb_dirs_from_angles

@dataclass
class Tuning:
    """Hand-tuning knobs.  Angles in radians (use np.radians(x) to write degrees)."""
    flex_deadband: float = np.radians(6.0)   # flexion below this (after neutral subtraction) counts as 0: kills the residual bend of an extended hand
    flex_gain: float = 1.0                   # >1 exaggerates finger flexion, <1 reduces it
    yaw_gain: float = 1.0                    # 0 disables finger spread/tilt entirely
    yaw_deadband: float = np.radians(3.0)    # lateral angle below this counts as 0
    fade_lo: float = 0.25                    # yaw is trusted less as the proximal bone points out of the palm plane:
    fade_hi: float = 0.50                    #   weight 0 at planar <= fade_lo, 1 at planar >= fade_hi (planar ~ cos(flexion))
    thumb_ip_deadband: float = np.radians(6.0)
    use_rest_offsets: bool = True            # False = strict command = -angle (ignores the robot's built-in rest bend)


@dataclass
class Calibration:
    """Per-user reference poses.  `open` = hand flat, fingers fully extended (removes residual bend and neutral spread).
    `half` = fingers closed about half way, 45 to 60 deg of MCP flexion (measures the lateral drift that comes with
    flexion; a full fist is not used because the lateral angle is ill-defined when the bone points out of the palm plane).
    Each holds, per finger, the median (mcp, pip, dip, lat) and the thumb IP flexion measured in that pose."""
    open: dict | None = None
    half: dict | None = None

    def save(self, path):
        Path(path).write_text(json.dumps(dict(open=self.open, half=self.half), indent=1))

    @classmethod
    def load(cls, path):
        p = Path(path)
        if not p.exists():
            return cls()
        d = json.loads(p.read_text())
        return cls(d.get("open"), d.get("half"))


def _pose_summary(frames):
    """frames: list of HandFeatures -> dict of medians (robust to a noisy frame)."""
    out = {}
    for name in FINGER_ORDER:
        out[name] = {k: float(np.median([getattr(f.fingers[name], k) for f in frames])) for k in ("mcp", "pip", "dip", "lat")}
    out["thumb_ip"] = float(np.median([f.thumb_ip for f in frames]))
    return out



def map_joints(ang, qual, ref, tuning: Tuning | None = None, cal: Calibration | None = None):
    """ang, qual: arrays from angles.joint_array.  Returns actuator targets in the model's actuator order."""
    tn, cal = tuning or Tuning(), cal or Calibration()
    o, half = cal.open, cal.half
    u = np.zeros(ref.model.nu)
    rest_on = 1.0 if tn.use_rest_offsets else 0.0

    def put(name, val):
        u[ref.act_index[name]] = val

    def flex(x, x0):
        """neutral-subtracted, dead-banded, scaled flexion (unsigned angles cannot be negative)."""
        return tn.flex_gain * max(0.0, x - x0 - tn.flex_deadband)

    for k, name in enumerate(FINGER_ORDER):
        mcp, pip, dip, yaw = ang[4 * k:4 * k + 4]
        r = ref.rest[name]
        n0 = o[name] if o else dict(mcp=0.0, pip=0.0, dip=0.0, lat=0.0)
        couple = 0.0       # flexion-coupled lateral drift, measured between the open and the half-closed calibration pose
        if o and half and half[name]["mcp"] - n0["mcp"] > np.radians(30.0):
            couple = (half[name]["lat"] - n0["lat"]) / (half[name]["mcp"] - n0["mcp"])
        lat = yaw - n0["lat"] - couple * (mcp - n0["mcp"])
        lat = np.sign(lat) * max(0.0, abs(lat) - tn.yaw_deadband)
        w = float(np.clip((qual[4 * k + 3] - tn.fade_lo) / max(tn.fade_hi - tn.fade_lo, 1e-6), 0.0, 1.0))
        put(f"{name}_yaw_act", w * (tn.yaw_gain * lat - rest_on * r["lat"]))
        put(f"{name}_pitch_act", -flex(mcp, n0["mcp"]) + rest_on * r["mcp"])
        put(f"{name}_tip_act", -flex(max(dip - n0["dip"], pip - n0["pip"]), 0.0) + rest_on * r["pip"])      # larger of PIP and DIP; + the robot's built-in PIP bend, so a straight finger is straight
    a, b = thumb_dirs_from_angles(ang)
    yaw, roll, pitch = ref.solve_thumb(a, b)
    put("thumb_yaw_act", yaw)
    put("thumb_roll_act", roll)
    put("thumb_pitch_act", pitch)
    ip0 = o["thumb_ip"] if o else 0.0
    ip = max(0.0, ang[J_THUMB + 4] - ip0 - tn.thumb_ip_deadband)
    put("Thumb_tip_act", -(ip - ref.thumb_rest_ip) / 2.0)
    return np.clip(u, ref.ctrl_lo, ref.ctrl_hi)


def mapping_table(ref, tuning: Tuning | None = None):
    """Human-readable rows: (actuator, source joint, formula with numbers, actuator range in degrees)."""
    tn = tuning or Tuning()
    rest_on = 1.0 if tn.use_rest_offsets else 0.0
    d = np.degrees
    rows = []

    def rng(name):
        i = ref.act_index[name]
        return f"{d(ref.ctrl_lo[i]):.0f}..{d(ref.ctrl_hi[i]):.0f}"

    for name in FINGER_ORDER:
        r = ref.rest[name]
        rows.append((f"{name}_yaw_act", f"{name}_yaw", f"w*({tn.yaw_gain:g}*yaw {-d(rest_on * r['lat']):+.1f} deg)", rng(f"{name}_yaw_act")))
        rows.append((f"{name}_pitch_act", f"{name}_mcp", f"-mcp {d(rest_on * r['mcp']):+.1f} deg", rng(f"{name}_pitch_act")))
        rows.append((f"{name}_tip_act", f"{name}_pip, {name}_dip", f"-max(pip, dip) {d(rest_on * r['pip']):+.1f} deg", rng(f"{name}_tip_act")))
    for act in ("thumb_yaw_act", "thumb_roll_act", "thumb_pitch_act"):
        rows.append((act, "Thumb_cmc_yaw/elev, Thumb_mcp/azim", "nearest robot pose (table search)", rng(act)))
    rows.append(("Thumb_tip_act", "Thumb_ip", f"-(ip {-d(ref.thumb_rest_ip):+.1f} deg)/2", rng("Thumb_tip_act")))
    return rows
