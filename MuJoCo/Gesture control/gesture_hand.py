#!/usr/bin/env python
"""Webcam hand gestures -> DexHand in MuJoCo, in one program.

A webcam frame goes through MediaPipe's hand landmarker, the 21 world landmarks
are turned into human joint angles (angles.py), those are mapped onto the
DexHand's 19 actuators (mapper.py, retarget.py), and the MuJoCo simulation is
stepped and drawn in its own window.

    python gesture_hand.py                 # webcam 0, right hand
    python gesture_hand.py --hand left     # if you show your left hand
    python gesture_hand.py --camera 1      # another webcam
    python gesture_hand.py --simulate      # animated synthetic hand, no webcam needed

Keys (the webcam window must have focus):
    q / Esc  quit
    c        calibrate the open hand   (hand flat, fingers fully extended, hold ~1.5 s)
    v        calibrate the half-closed hand (fingers curled about half way, hold ~1.5 s)
    x        clear the calibration
    r        reset the hand to its rest pose
"""
import argparse
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

try:
    import cv2
    import mujoco
    import mujoco.viewer
except ImportError as e:  # pragma: no cover
    raise SystemExit("missing package: pip install -r requirements.txt") from e

from retarget import Calibration, Retargeter, RobotReference

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT.parent / "DexHand_model" / "mjcf" / "DexHand.xml"   # the shared model of this repository
HAND_MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")
HAND_MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"

HOLD_S = 0.25        # hand lost for less than this: keep following the last target
RELAX_S = 1.5        # hand lost for longer than this: return slowly to the rest pose
MAX_RATE = 8.0       # rad/s, largest change of any actuator command (avoids jumps when the hand reappears)


# --------------------------------------------------------------------------- skeleton drawing
# MediaPipe hand topology: 0 wrist; 1-4 thumb (CMC, MCP, IP, tip); 5-8 index; 9-12 middle;
# 13-16 ring; 17-20 pinky (MCP, PIP, DIP, tip).  Colors are BGR.
FINGER_CHAINS = {
    "thumb":  ((0, 1, 2, 3, 4),     (0, 140, 255)),    # orange
    "index":  ((0, 5, 6, 7, 8),     (0, 230, 255)),    # yellow
    "middle": ((9, 10, 11, 12),     (80, 220, 0)),     # green
    "ring":   ((13, 14, 15, 16),    (255, 160, 0)),    # light blue
    "pinky":  ((0, 17, 18, 19, 20), (255, 60, 200)),   # purple
}
PALM_EDGES = ((5, 9), (9, 13), (13, 17))               # knuckle line, closes the palm
PALM_COLOR = (220, 220, 220)


def draw_skeleton(img, pts):
    """pts: (21, 2) pixel coordinates. Draws bones as lines, then the landmarks as dots on top."""
    p = [tuple(int(round(c)) for c in q) for q in pts]
    for a, b in PALM_EDGES:
        cv2.line(img, p[a], p[b], PALM_COLOR, 2, cv2.LINE_AA)
    for chain, color in FINGER_CHAINS.values():
        for a, b in zip(chain[:-1], chain[1:]):
            cv2.line(img, p[a], p[b], color, 3, cv2.LINE_AA)
    for i, q in enumerate(p):
        color = PALM_COLOR if i == 0 else next(c for ch, c in FINGER_CHAINS.values() if i in ch)
        cv2.circle(img, q, 5, color, -1, cv2.LINE_AA)
        cv2.circle(img, q, 5, (30, 30, 30), 1, cv2.LINE_AA)   # dark outline, visible on any background


# --------------------------------------------------------------------------- hand sources
def ensure_hand_model(path: Path):
    """Download MediaPipe's hand landmarker once."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading hand_landmarker.task (once) -> {path}")
    urllib.request.urlretrieve(HAND_MODEL_URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HAND_MODEL_SHA256:
        print("warning: the downloaded model's SHA-256 differs from the published one")


class WebcamHand:
    """Webcam + MediaPipe HandLandmarker. next() -> (preview image, world landmarks (21,3) or None)."""

    def __init__(self, index, width, height, confidence):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self.mp = mp
        ensure_hand_model(HAND_MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            # model passed as bytes: MediaPipe cannot open paths with accents on Windows (e.g. "Mecatrônica")
            base_options=mp_python.BaseOptions(model_asset_buffer=HAND_MODEL_PATH.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=confidence,
            min_hand_presence_confidence=confidence,
            min_tracking_confidence=confidence,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {index} (try --camera 1)")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.last_ts_ms = -1

    def next(self):
        ok, frame = self.cap.read()
        if not ok:
            raise SystemExit("camera read failed")
        ts_ms = max(self.last_ts_ms + 1, time.monotonic_ns() // 1_000_000)   # VIDEO mode needs increasing timestamps
        self.last_ts_ms = ts_ms
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts_ms)

        preview = cv2.flip(frame, 1)                     # mirrored, like looking in a mirror
        if not res.hand_world_landmarks:
            return preview, None
        h, w = preview.shape[:2]
        # image landmarks are normalised to [0, 1]; x is flipped to match the mirrored preview
        draw_skeleton(preview, [((1.0 - p.x) * w, p.y * h) for p in res.hand_landmarks[0]])
        lm = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]])
        return preview, lm

    def close(self):
        self.cap.release()
        self.landmarker.close()


class SyntheticHand:
    """Animated hand from synthetic.py at ~30 Hz, for trying the program without a webcam."""

    def __init__(self):
        import synthetic
        self.synthetic = synthetic
        self.rot = synthetic.rot_about([1, 0.3, 0.2], 0.6)
        self.t0 = time.monotonic()
        self.next_t = self.t0

    def next(self):
        self.next_t += 1 / 30
        time.sleep(max(0.0, self.next_t - time.monotonic()))
        lm = self.synthetic.animated_hand(time.monotonic() - self.t0, +1, self.rot)
        preview = np.full((480, 640, 3), 40, np.uint8)
        cv2.putText(preview, "simulated hand", (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        # orthographic view of the world landmarks (metres), wrist placed low in the image, 1800 px per metre
        xy = (lm[:, :2] - lm[0, :2]) * 1800.0
        draw_skeleton(preview, np.column_stack([320 - xy[:, 0], 420 - xy[:, 1]]))
        return preview, lm

    def close(self):
        pass


# --------------------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    ap.add_argument("--hand", choices=["right", "left"], default="right", help="which hand you show the camera")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--confidence", type=float, default=0.5, help="MediaPipe detection/tracking confidence")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="DexHand MJCF file")
    ap.add_argument("--calibration", default=str(ROOT / "calibration.json"))
    ap.add_argument("--simulate", action="store_true", help="animated synthetic hand instead of the webcam")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home >= 0:                                        # start at q = 0 (straight fingers), the pose of command 0,
        mujoco.mj_resetDataKeyframe(model, data, home)   # not at qpos0 = the joint refs (the pose the meshes were drawn in)
    mujoco.mj_forward(model, data)
    ref = RobotReference(model)                          # rest offsets, palm frame, thumb table, from the MJCF
    rt = Retargeter(ref, args.hand, calibration=Calibration.load(args.calibration))
    print(f"model: {Path(args.model).name}, {model.nu} actuators; "
          f"calibration: open={'yes' if rt.cal.open else 'no'}, half={'yes' if rt.cal.half else 'no'}")

    source = SyntheticHand() if args.simulate else WebcamHand(args.camera, args.width, args.height, args.confidence)
    window = "webcam (q quit | c open-hand cal | v half-closed cal | x clear | r reset)"

    rest = np.zeros(model.nu)                            # command 0 = the model's rest pose
    target = rest.copy()                                 # latest target from the retargeting
    cmd = rest.copy()                                    # rate-limited command written to data.ctrl
    max_step = MAX_RATE * model.opt.timestep
    last_hand_t = None
    sim_start = time.monotonic()

    print("running. Keys in the webcam window: q quit, c open-hand calibration, "
          "v half-closed calibration, x clear calibration, r reset")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        try:
            while viewer.is_running():
                # 1. one webcam frame -> landmarks -> actuator targets
                preview, lm = source.next()
                now = time.monotonic()
                if lm is not None:
                    if last_hand_t is None or now - last_hand_t > RELAX_S:
                        rt.reset()                       # hand came back after a long absence: restart the filter
                    was_cal = rt.calibrating
                    target, _ = rt.process(lm, now)
                    if was_cal and not rt.calibrating:
                        rt.cal.save(args.calibration)
                        print(f"calibration '{was_cal}' saved to {args.calibration}")
                    last_hand_t = now

                lost_for = None if last_hand_t is None else now - last_hand_t
                if lost_for is None or lost_for > RELAX_S:
                    desired, status = rest, "no hand: rest pose"
                elif lost_for > HOLD_S:
                    desired, status = cmd.copy(), "hand lost: holding"
                else:
                    desired, status = target, "tracking"
                if rt.calibrating:
                    status = f"calibrating '{rt.calibrating}': hold still"

                # 2. advance the physics to the wall clock, moving the commands toward the target
                with viewer.lock():
                    sim_target = now - sim_start
                    if sim_target - data.time > 0.1:     # fell far behind (window dragged, etc.): skip ahead
                        sim_start = now - data.time - model.opt.timestep
                        sim_target = now - sim_start
                    while data.time < sim_target:
                        cmd += np.clip(desired - cmd, -max_step, max_step)
                        np.clip(cmd, ref.ctrl_lo, ref.ctrl_hi, out=cmd)
                        data.ctrl[:] = cmd
                        mujoco.mj_step(model, data)
                viewer.sync()

                # 3. webcam window and keys
                cv2.putText(preview, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow(window, preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("c"):
                    rt.start_calibration("open")
                    print("calibrating OPEN hand: hand flat, fingers fully extended, hold still ~1.5 s")
                elif key == ord("v"):
                    rt.start_calibration("half")
                    print("calibrating HALF-CLOSED hand: fingers curled about half way, hold still ~1.5 s")
                elif key == ord("x"):
                    rt.cal.open = rt.cal.half = None
                    Path(args.calibration).unlink(missing_ok=True)
                    print("calibration cleared")
                elif key == ord("r"):
                    rt.reset()
                    target = rest.copy()
                    last_hand_t = None
                    print("reset to rest pose")
        except KeyboardInterrupt:
            pass
        finally:
            source.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
