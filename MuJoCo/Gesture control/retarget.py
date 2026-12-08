"""Human joint features -> DexHand actuator targets.

Design rule: nothing about the robot is typed in by hand.  Rest offsets,
the palm frame and the thumb workspace are all measured from the MJCF with
forward kinematics when the model is loaded, so the mapping follows the
model if the XML is edited.

Findings from the DexHand_patched.xml this was written against
(check_model.py re-derives and prints them):

* 19 position actuators, 27 hinge joints.  Per finger the controllable DOF
  are  yaw, pitch (MCP flexion) and ONE distal flexion command: the
  *_tip joint is tied 1:1 to the *_knuckle joint by an equality
  constraint, so the actuator on *_tip drives PIP and DIP together.
* Flexion is a NEGATIVE joint angle; ctrlrange equals the joint range.
* Finger yaw is positive toward the thumb side for every finger.
* The robot is a RIGHT hand (x cross y of its palm frame points out of
  the palm).
* thumb_roll rotates about the thumb metacarpal's own axis, so it does not
  move the metacarpal; it only changes the plane in which thumb_pitch
  flexes.  The thumb therefore cannot be a one-to-one angle mapping and is
  solved by matching bone directions against a table built from the model.
* Wrist joints are left at neutral: hand landmarks carry no forearm
  reference, so wrist flexion/deviation is not observable.
"""
from __future__ import annotations

import numpy as np

try:
    import mujoco
except ImportError as e:  # pragma: no cover
    raise SystemExit("pip install mujoco") from e

from angles import ChiralityEstimator, HandFeatures, extract, joint_array, unit
from mapper import Calibration, Tuning, _pose_summary, map_joints, mapping_table  # noqa: F401  (re-exported)

FINGER_NAMES = ("Index", "Middle", "Ring", "Pinky")
NEUTRAL_ACTUATORS = ("Wrist_lower_pitch_act", "Wrist_upper_yaw_act", "Wrist_upper_pitch_3_act")


def _bid(model, name):
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if i < 0:
        raise KeyError(f"body '{name}' not found in the model")
    return i


def _jadr(model, name):
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if i < 0:
        raise KeyError(f"joint '{name}' not found in the model")
    return int(model.jnt_qposadr[i]), i


def _sag(c):
    return float(np.arctan2(c[2], c[1]))


def _lat(c):
    return float(np.arctan2(c[0], c[1]))


class RobotReference:
    """Everything the retargeting needs to know about the robot, from FK at q = 0."""

    def __init__(self, model, yaw_n=29, roll_n=19, pitch_n=19):
        self.model = model
        self.data = mujoco.MjData(model)
        self.act_index = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
                          for i in range(model.nu)}
        self.ctrl_lo = model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_hi = model.actuator_ctrlrange[:, 1].copy()
        self._fk({})
        self._palm_frame()
        self._finger_rest()
        self._thumb_table(yaw_n, roll_n, pitch_n)

    # -- forward kinematics helpers --------------------------------------
    def _fk(self, q):
        d = self.data
        d.qpos[:] = 0.0
        for name, v in q.items():
            d.qpos[_jadr(self.model, name)[0]] = v
        mujoco.mj_kinematics(self.model, d)

    def _p(self, body):
        return self.data.xpos[_bid(self.model, body)].copy()

    def _palm_frame(self):
        wrist = self._p("Wrist_upper")
        y = unit(self._p("Middle_knuckle_1") - wrist)
        xr = self._p("Index_knuckle_1") - self._p("Pinky_knuckle_1")
        x = unit(xr - xr.dot(y) * y)
        self.R = np.stack([x, y, np.cross(x, y)])
        self.wrist = wrist

    def _finger_rest(self):
        self.rest = {}
        for f in FINGER_NAMES:
            meta = self.R @ (self._p(f + "_knuckle_1") - self.wrist)
            prox = self.R @ (self._p(f + "_mlp") - self._p(f + "_plp"))
            mid = self.R @ (self._p(f + "_tip") - self._p(f + "_mlp"))
            self.rest[f] = dict(
                mcp=_sag(prox) - _sag(meta),     # relative sagittal angle at q=0
                pip=_sag(mid) - _sag(prox),
                lat=_lat(prox),
            )

    def _thumb_dirs(self, q):
        self._fk(q)
        cmc, plp = self._p("cmc_b"), self._p("Thumb_plp")
        mlp, tip = self._p("Thumb_mlp"), self._p("Thumb_tip")
        return (self.R @ unit(plp - cmc), self.R @ unit(mlp - plp), self.R @ unit(tip - mlp))

    def _thumb_table(self, yaw_n, roll_n, pitch_n):
        rng = {}
        for j in ("thumb_yaw", "thumb_roll", "thumb_pitch"):
            _, jid = _jadr(self.model, j)
            rng[j] = self.model.jnt_range[jid]
        yaws = np.linspace(*rng["thumb_yaw"], yaw_n)
        rolls = np.linspace(*rng["thumb_roll"], roll_n)
        pitches = np.linspace(*rng["thumb_pitch"], pitch_n)
        rows_q, A, B = [], [], []
        for y in yaws:
            for r in rolls:
                for p in pitches:
                    a, b, _ = self._thumb_dirs({"thumb_yaw": y, "thumb_roll": r, "thumb_pitch": p})
                    rows_q.append((y, r, p))
                    A.append(a)
                    B.append(b)
        self.thumb_q = np.array(rows_q)          # (N,3) yaw, roll, pitch
        self.thumb_A = np.array(A)               # (N,3) metacarpal direction
        self.thumb_B = np.array(B)               # (N,3) proximal phalanx direction
        _, b0, c0 = self._thumb_dirs({})
        self.thumb_rest_ip = float(np.arccos(np.clip(b0 @ c0, -1, 1)))

    # -- thumb solve ------------------------------------------------------
    def solve_thumb(self, a_h, b_h, w_a=2.0, w_b=1.0, roll_reg=0.003):
        """Pick (yaw, roll, pitch) whose bone directions are closest to the human's."""
        cost = (w_a * (1.0 - self.thumb_A @ a_h) + w_b * (1.0 - self.thumb_B @ b_h)
                + roll_reg * self.thumb_q[:, 1] ** 2)
        return self.thumb_q[int(np.argmin(cost))]


class OneEuro:
    """One Euro filter (Casiez et al. 2012), vectorised over the 19 channels."""

    def __init__(self, min_cutoff=1.5, beta=0.3, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(dt, cutoff):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t, 1e-3)
        a_d = self._alpha(dt, self.d_cutoff)
        dx = (x - self.x) / dt
        self.dx = a_d * dx + (1 - a_d) * self.dx
        a = self._alpha(dt, self.min_cutoff + self.beta * np.abs(self.dx))
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x.copy()



class Retargeter:
    """Features -> clipped, filtered target vector in the model's actuator order."""

    def __init__(self, ref: RobotReference, hand: str = "right", filt: OneEuro | None = None,
                 tuning: Tuning | None = None, calibration: Calibration | None = None):
        self.ref = ref
        self.tuning = tuning or Tuning()
        self.cal = calibration or Calibration()
        self._cal_kind, self._cal_frames, self._cal_n = None, [], 0
        self.chirality = ChiralityEstimator(+1 if hand == "right" else -1)
        self.filt = filt or OneEuro()
        self.nu = ref.model.nu

    def raw_targets(self, f: HandFeatures) -> np.ndarray:
        """features -> joint-angle array (angles.py) -> actuator targets (mapper.py)."""
        self.last_joints = joint_array(f)
        return map_joints(*self.last_joints, self.ref, self.tuning, self.cal)

    def process(self, lm, t_s: float):
        """lm: (21,3) world landmarks; t_s: capture time in seconds. Returns (targets, features)."""
        used = self.chirality.chirality
        feats = extract(lm, used)
        c = self.chirality.update(lm, feats)
        if c != used:                        # chirality flipped on this frame: redo the z-dependent parts
            feats = extract(lm, c)
        if self._cal_kind:
            self._cal_frames.append(feats)
            if len(self._cal_frames) >= self._cal_n:
                summary = _pose_summary(self._cal_frames)
                setattr(self.cal, self._cal_kind, summary)
                self._cal_kind, self._cal_frames = None, []
                self.filt.reset()
        self.last_raw = self.raw_targets(feats)
        u = np.clip(self.filt(self.last_raw, t_s), self.ref.ctrl_lo, self.ref.ctrl_hi)
        return u, feats

    def start_calibration(self, kind: str, n_frames: int = 45):
        """kind 'open' (hand flat, fingers fully extended) or 'half' (fingers closed about half way). Finishes after n_frames hand frames."""
        assert kind in ("open", "half")
        self._cal_kind, self._cal_frames, self._cal_n = kind, [], n_frames

    @property
    def calibrating(self):
        return self._cal_kind

    def reset(self):
        self.filt.reset()
