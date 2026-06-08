"""
sleep_gatekeeper.py

Low-compute sleep-state detector (POC).

Uses Ultralytics YOLO pose estimation + OpenCV to decide, from spatial geometry
AND temporal stillness, whether a person is SLEEPING or AWAKE. Emits a smoothed
state intended as the cheap first stage of a cascaded pipeline; any downstream
consumer (e.g. a heavier model) is out of scope and handled elsewhere.

Why stillness matters: a single frame of geometry only tells you POSTURE
(horizontal vs upright), not sleep. Lying awake (reading/phone) is horizontal but
moving; sleep is horizontal AND still over time. So a frame only counts as
sleep-evidence when posture is horizontal *and* recent motion is low.

All durations are expressed in SECONDS and converted to frame counts using the
measured source FPS, so behaviour is portable across cameras/files/hardware
instead of silently changing with frame rate.

Structure:
    1. Geometry helpers        -> pure math, no state
    2. SleepStateTracker       -> hysteresis state machine (fps-aware)
    3. PoseGatekeeper          -> model wrapper + posture + stillness extraction
    4. main()                  -> video/camera loop, drawing, exception handling
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover
    # The sleep logic (and the DeepStream backend, which gets detections from
    # nvinfer/nvtracker) don't need Ultralytics. Only the OpenCV backend loading a
    # .pt model does -> defer the hard error to PoseGatekeeper model load.
    YOLO = None


# --------------------------------------------------------------------------- #
# COCO keypoint indices (Ultralytics pose output order)
# --------------------------------------------------------------------------- #
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12


# --------------------------------------------------------------------------- #
# RTSP / live-stream mode.
# POC default is FALSE: --source is a video file or webcam, and end-of-file
# stops the loop. Flip this to True (or pass --rtsp) to treat --source as a live
# RTSP/network stream: low-latency buffering + auto-reconnect, no EOF stop.
# --------------------------------------------------------------------------- #
RTSP_MODE = False
RTSP_RECONNECT_BACKOFF_SEC = 2.0        # wait between reconnect attempts
RTSP_MAX_RECONNECT_ATTEMPTS = 0         # 0 = retry forever
RTSP_FPS_WARMUP_FRAMES = 30             # frames sampled to measure true stream fps
RTSP_TRANSIENT_READ_RETRIES = 5         # tight re-reads before declaring the link dead


# --------------------------------------------------------------------------- #
# Default I/O folders (next to this script). With no --source, every video in
# inputs/ is processed and a per-video JSON log is written to outputs/.
# --------------------------------------------------------------------------- #
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR / "inputs"
OUTPUT_DIR = SCRIPT_DIR / "outputs"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg"}


# --------------------------------------------------------------------------- #
# Tunable thresholds. Durations are in SECONDS; frame counts are derived from
# the runtime FPS inside the tracker / gatekeeper.
# --------------------------------------------------------------------------- #
@dataclass
class HeuristicConfig:
    # --- spatial thresholds ---
    aspect_ratio_thresh: float = 1.3        # width/height above this => horizontal box
    spinal_angle_low: float = 25.0          # tolerance (deg): torso within this of the reference
                                            # axis => "lying". Circular on mod-180 (a line and its
                                            # 180-flip are the same orientation).
    spinal_angle_high: float = 155.0        # LEGACY (= 180 - low). Kept for back-compat; the
                                            # circular alignment test uses spinal_angle_low alone.
    keypoint_conf_thresh: float = 0.5       # min confidence for a keypoint to be trusted

    # --- camera-relative posture (F3/F4 angle fix) ---
    reference_angle_deg: Optional[float] = None  # the bed / lie long-axis as it appears IN THE
                                                 # IMAGE (deg, [0,180)). None => image x-axis
                                                 # (side-on assumption). A lying body's torso runs
                                                 # ~parallel to this axis; set it per fixed camera
                                                 # so "lying" is judged relative to the bed, not
                                                 # the horizontal. Read it off a calibration run
                                                 # (the per-run "spine median" hint, or the log).
    require_wide_box: bool = True            # also demand a wide bbox for "horizontal". Reliable
                                            # only side-on; turn OFF (--no-wide-box) for angled /
                                            # overhead CCTV, where a lying body's box is NOT wide
                                            # (foreshortening / fetal curl => tall or square box).

    # --- keypoint smoothing (One-Euro) ---
    smoothing_enabled: bool = True          # adaptive low-pass on keypoints before posture/motion
    oneeuro_min_cutoff: float = 1.0         # lower => more smoothing when still (kills jitter)
    oneeuro_beta: float = 0.02              # higher => less lag on fast motion, but weaker jitter
                                            # kill. 0.02 measured: ~0.37x jitter std, ~1-frame
                                            # step response. Bias low: stillness is the job here.

    # --- temporal stillness ---
    stillness_window_sec: float = 2.0       # window over which motion is averaged
    bbox_motion_thresh: float = 0.02        # bbox-fallback "still" threshold (mean corner
                                            # displacement / diagonal) used when torso keypoints
                                            # are occluded (e.g. blanket). Box is steadier than
                                            # raw keypoints, so this sits below motion_thresh.
                                            # TUNE per camera alongside motion_thresh.
    micro_motion_thresh: float = 0.01       # PEAK per-frame motion allowed over the stillness
                                            # window for true sleep (F1 guard). Sits between the
                                            # measured deep-sleep floor (~0.0003) and the looser
                                            # mean gate `motion_thresh` (0.03): an awake-but-
                                            # low-motion subject hovering at 0.01-0.02 passes the
                                            # mean gate but trips this peak gate, so does NOT read
                                            # as sleeping. Does NOT catch a perfectly motionless
                                            # awake person (no signal exists) — that needs eye/
                                            # face cues or a temporal model. TUNE per camera.
    motion_thresh: float = 0.03             # mean per-kp displacement / bbox-diagonal per frame;
                                            # below => "still". Grounding: smoothed jitter floor is
                                            # ~0.002-0.007 (sub-px to ~1px), a real turn is >>0.03,
                                            # so 0.03 sits ~5-15x above noise. Could tighten to
                                            # 0.01-0.015 for sensitivity. TUNE per camera: the px
                                            # floor shifts with subject size (the /diag normalizes
                                            # most of it, not all). Sleepers are still ~98% of the
                                            # time (position shifts avg ~1.6/hr), so false "motion"
                                            # is the failure to guard against.

    # --- hysteresis (seconds) ---
    sleep_confirm_sec: float = 3.0          # horizontal+still this long: AWAKE -> SLEEPING.
                                            # Real sleep is a sustained state, not a moment of
                                            # lying down -> a long confirm (~30s) is correct for
                                            # production. Set to 3s here so short (~8s) Veo/stock
                                            # test clips trigger with margin (2s stillness window
                                            # + 3s confirm + room for a detection dropout). RAISE
                                            # for real deployment.
    # Waking from SLEEPING has two paths so that turning over in sleep is NOT a wake-up:
    wake_posture_sec: float = 3.0           # NOT horizontal (sat up / left bed) this long -> AWAKE.
                                            #   Strong signal, so relatively fast.
    wake_motion_sec: float = 6.0            # horizontal but MOVING (restless/turning) this long
                                            #   -> AWAKE. Tolerates a few seconds of turning; if the
                                            #   subject settles back to still, it stays SLEEPING.
    passive_confirm_sec: float = 2.0        # no person this long: -> PASSIVE (empty/idle scene)

    # --- multi-person tracking (F8) ---
    track_max_lost_sec: float = 5.0         # drop a track unseen this long (frees per-ID state;
                                            # a person returning after this is simply a new ID).


# --------------------------------------------------------------------------- #
# 1. GEOMETRY HELPERS  (pure functions, no mutable state)
# --------------------------------------------------------------------------- #
def bbox_aspect_ratio(x1: float, y1: float, x2: float, y2: float) -> float:
    """Width / Height of a bounding box. Returns 0.0 on degenerate height."""
    width = abs(x2 - x1)
    height = abs(y2 - y1)
    if height <= 1e-6:
        return 0.0
    return width / height


def midpoint(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Midpoint of two (x, y) points."""
    return (p1 + p2) / 2.0


def spinal_angle_deg(shoulder_mid: np.ndarray, hip_mid: np.ndarray) -> float:
    """
    Absolute angle (degrees) of the shoulder->hip vector relative to the
    horizontal x-axis, folded into [0, 180].

    ~0 or ~180  => torso lying horizontal
    ~90         => torso upright
    """
    dx = hip_mid[0] - shoulder_mid[0]
    dy = hip_mid[1] - shoulder_mid[1]
    angle = abs(math.degrees(math.atan2(dy, dx)))
    return angle


def angle_aligned(angle: float, reference: float, tol: float) -> bool:
    """
    True if `angle` is within `tol` degrees of `reference`, treating both as
    undirected line orientations (mod 180 — a line and its 180-flip are the same).
    With reference=0 this is exactly the old "< low OR > (180-low)" test.
    """
    d = abs(angle - reference) % 180.0
    d = min(d, 180.0 - d)                    # circular distance on the half-circle
    return d < tol


def circular_mean_deg(angles, period: float = 180.0) -> Optional[float]:
    """
    Mean orientation of a set of angles on a mod-`period` circle. For undirected
    lines (a torso axis) period=180 — so 170° and 10° average to ~0°, not 90°.
    Returns None if the angles cancel out (no dominant direction). Used to
    auto-estimate the lie/reference axis from a clip's spine angles.
    """
    scale = 2.0 * math.pi / period           # map [0,period) -> full circle
    s = sum(math.sin(a * scale) for a in angles)
    c = sum(math.cos(a * scale) for a in angles)
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return None
    return (math.atan2(s, c) / scale) % period


def is_horizontal_posture(aspect_ratio: float, angle: float, cfg: HeuristicConfig) -> bool:
    """
    A posture is 'Horizontal' (lying) when the torso is aligned with the lie axis:
      - spinal angle within `spinal_angle_low` of the reference axis
        (reference = image x-axis when `reference_angle_deg` is None — the side-on
        default; a per-camera value handles angled / overhead CCTV, F3/F4), AND
      - the bbox is wide (only when `require_wide_box`; angled views give
        unreliable aspect, so calibrated cameras switch this off).
    """
    reference = cfg.reference_angle_deg if cfg.reference_angle_deg is not None else 0.0
    spine_horizontal = angle_aligned(angle, reference, cfg.spinal_angle_low)
    box_horizontal = (aspect_ratio > cfg.aspect_ratio_thresh) if cfg.require_wide_box else True
    return box_horizontal and spine_horizontal


# --------------------------------------------------------------------------- #
# Per-frame evaluation result (container passed between layers)
# --------------------------------------------------------------------------- #
@dataclass
class FrameMetrics:
    detected: bool = False
    aspect_ratio: float = 0.0
    spinal_angle: float = 0.0
    horizontal: bool = False                # spatial posture only
    motion: float = float("nan")            # normalized per-frame keypoint displacement
    still: bool = False                     # temporal: low MEAN motion over the window
    micro_motion: float = float("nan")      # PEAK motion over the window (F1 micro-motion gate)
    micro_still: bool = True                # peak below micro_motion_thresh (genuinely quiet)
    occluded: bool = False                  # torso keypoints unreliable (covered); posture/motion
                                            # below are bbox-fallback estimates, not keypoint-based
    sleep_evidence: bool = False            # horizontal AND still AND micro_still
    bbox: Optional[tuple] = None            # (x1, y1, x2, y2)
    keypoints: Optional[np.ndarray] = None  # (17, 3) -> x, y, conf
    track_id: Optional[int] = None          # ByteTrack person ID (F8 multi-person)
    state: Optional[str] = None             # this person's smoothed state (filled by gatekeeper)
    changed: bool = False                   # state transitioned this frame
    sleep_streak: int = 0                   # per-person tracker streaks (for log/HUD)
    restless_streak: int = 0
    upright_streak: int = 0
    absent_streak: int = 0
    reason: str = ""                        # human-readable note (missing kpts etc.)


# --------------------------------------------------------------------------- #
# 2. STATE MACHINE  (hysteresis, fps-aware)
# --------------------------------------------------------------------------- #
class SleepStateTracker:
    """
    Counter-based hysteresis to debounce frame-to-frame flicker. Second-based
    config is converted to frame counts using the runtime FPS. `update()`
    returns the smoothed state; `changed` flags transitions for the caller.

    Three states:
      AWAKE    - person present, not (yet) sleeping
      SLEEPING - person present, horizontal + still long enough
      PASSIVE  - no person / no movement in the scene long enough (empty/idle)
    """

    AWAKE = "AWAKE"
    SLEEPING = "SLEEPING"
    PASSIVE = "PASSIVE"

    def __init__(self, cfg: HeuristicConfig, fps: float):
        self.cfg = cfg
        self.fps = fps

        # seconds -> frames
        self.frames_to_sleep = max(1, round(cfg.sleep_confirm_sec * fps))
        self.frames_wake_posture = max(1, round(cfg.wake_posture_sec * fps))
        self.frames_wake_motion = max(1, round(cfg.wake_motion_sec * fps))
        self.frames_to_passive = max(1, round(cfg.passive_confirm_sec * fps))

        self.state = self.AWAKE
        self.changed = False            # True on the frame a transition happened
        self._sleep_streak = 0          # consecutive sleep-evidence frames (-> SLEEPING)
        self._upright_streak = 0        # consecutive not-horizontal frames while SLEEPING
        self._restless_streak = 0       # consecutive horizontal-but-moving frames while SLEEPING
        self._absent_streak = 0         # consecutive no-person frames (-> PASSIVE)
        self.frame_index = 0

    def _reset_streaks(self) -> None:
        self._sleep_streak = 0
        self._upright_streak = 0
        self._restless_streak = 0

    def update(self, detected: bool, horizontal: bool = False, still: bool = False,
               occluded: bool = False) -> str:
        """
        Feed per-frame presence + posture + stillness. Returns the smoothed state.

        AWAKE -> SLEEPING : horizontal AND still for `sleep_confirm_sec`.
        SLEEPING -> AWAKE : two independent wake paths so that *turning over in
                            sleep does not wake the state*:
            - posture broken (NOT horizontal, e.g. sat up) for `wake_posture_sec`, OR
            - restless (horizontal but moving) for `wake_motion_sec`.
          Settling back to horizontal+still resets both -> stays SLEEPING.
        any -> PASSIVE   : no person for `passive_confirm_sec`. Brief dropouts
                           hold the current state; a returning person resumes AWAKE.

        `occluded` (torso keypoints covered, e.g. blanket): posture/stillness are
        best-effort bbox estimates. A covered horizontal+still box can still
        *enter* SLEEPING, but the posture-wake path is suppressed because a
        covered body cannot be trusted to read "sat up" -> occlusion holds the
        SLEEPING state instead of falsely waking it. Genuine thrashing (covered
        but clearly moving) can still wake via the motion path.
        """
        self.frame_index += 1
        prev_state = self.state
        sleep_evidence = detected and horizontal and still

        if not detected:
            self._absent_streak += 1
            self._reset_streaks()
            if self._absent_streak >= self.frames_to_passive:
                self.state = self.PASSIVE
            # else: hold current state through a brief dropout
            self.changed = self.state != prev_state
            return self.state

        # --- person present ---
        self._absent_streak = 0
        if self.state == self.PASSIVE:
            self.state = self.AWAKE              # scene re-occupied -> re-confirm from scratch
            self._reset_streaks()

        if self.state == self.AWAKE:
            self._sleep_streak = self._sleep_streak + 1 if sleep_evidence else 0
            if self._sleep_streak >= self.frames_to_sleep:
                self.state = self.SLEEPING
                self._upright_streak = 0
                self._restless_streak = 0

        elif self.state == self.SLEEPING:
            if occluded:
                # Torso covered: posture is unreliable, so never wake on "sat up".
                # Only a covered-but-clearly-moving box (thrashing) advances the
                # motion-wake path; anything else holds the SLEEPING state.
                if horizontal and not still:
                    self._restless_streak += 1
                    self._upright_streak = 0
                else:
                    self._upright_streak = 0
                    self._restless_streak = 0
            elif not horizontal:                 # sat up / posture change
                self._upright_streak += 1
                self._restless_streak = 0
            elif not still:                      # lying but moving (turning/restless)
                self._restless_streak += 1
                self._upright_streak = 0
            else:                                # horizontal + still -> calm sleep
                self._upright_streak = 0
                self._restless_streak = 0
            if (self._upright_streak >= self.frames_wake_posture
                    or self._restless_streak >= self.frames_wake_motion):
                self.state = self.AWAKE
                self._reset_streaks()

        self.changed = self.state != prev_state
        return self.state

    # convenience getters for the HUD
    @property
    def sleep_streak(self) -> int:
        return self._sleep_streak

    @property
    def upright_streak(self) -> int:
        return self._upright_streak

    @property
    def restless_streak(self) -> int:
        return self._restless_streak

    @property
    def absent_streak(self) -> int:
        return self._absent_streak


# --------------------------------------------------------------------------- #
# One-Euro filter (adaptive low-pass) for keypoint jitter
# --------------------------------------------------------------------------- #
class OneEuroKeypointSmoother:
    """
    Vectorized 1-Euro filter over a (K, 2) keypoint array. Smooths hard when the
    subject is slow (kills jitter — our still-person case) and lightly when fast
    (no lag on real motion). State is per-subject; call reset() on a track gap.
    Ref: Casiez et al., "1-Euro Filter".
    """

    def __init__(self, fps: float, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.rate = max(1.0, fps)
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None

    @staticmethod
    def _alpha(cutoff, rate: float):
        tau = 1.0 / (2.0 * math.pi * cutoff)     # cutoff may be scalar or ndarray
        te = 1.0 / rate
        return 1.0 / (1.0 + tau / te)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: (K, 2) raw coords -> (K, 2) smoothed coords."""
        if self._x_prev is None:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            return x

        dx = (x - self._x_prev) * self.rate
        a_d = self._alpha(self.d_cutoff, self.rate)
        edx = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(edx)   # speed-adaptive (K, 2)
        a = self._alpha(cutoff, self.rate)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = edx
        return x_hat


# --------------------------------------------------------------------------- #
# 3a. PER-PERSON TRACK STATE  (motion/stillness/smoothing + sleep tracker)
# --------------------------------------------------------------------------- #
class TrackState:
    """
    All per-person state, keyed by track ID in the gatekeeper (F8 multi-person).
    Holds its own keypoint/bbox motion history, One-Euro smoother, and its own
    `SleepStateTracker`, so each person's stillness and state evolve
    independently and never bridge across people.
    """

    def __init__(self, cfg: HeuristicConfig, fps: float):
        self.cfg = cfg
        window = max(2, round(cfg.stillness_window_sec * fps))
        self._motion_hist: deque = deque(maxlen=window)
        self._prev_kpts: Optional[np.ndarray] = None
        self._bbox_motion_hist: deque = deque(maxlen=window)
        self._prev_bbox: Optional[tuple] = None
        self._smoother: Optional[OneEuroKeypointSmoother] = (
            OneEuroKeypointSmoother(fps, cfg.oneeuro_min_cutoff, cfg.oneeuro_beta)
            if cfg.smoothing_enabled else None
        )
        self.tracker = SleepStateTracker(cfg, fps)
        self.last_seen = 0                   # gatekeeper frame index of last detection

    def reset_kpt_motion(self) -> None:
        """Drop keypoint-based history (keypoint discontinuity, e.g. occlusion).
        Leaves the bbox-motion track intact so a covered subject keeps a signal."""
        self._prev_kpts = None
        self._motion_hist.clear()
        if self._smoother is not None:
            self._smoother.reset()

    def reset_motion(self) -> None:
        """Full reset on a track gap: clears both keypoint and bbox tracks."""
        self.reset_kpt_motion()
        self._prev_bbox = None
        self._bbox_motion_hist.clear()

    def smooth(self, kpts: np.ndarray) -> np.ndarray:
        if self._smoother is not None:
            kpts[:, :2] = self._smoother(kpts[:, :2])
        return kpts

    def update_bbox_motion(self, bbox: tuple) -> tuple:
        """
        Bbox-only stillness: mean displacement of the four box corners since the
        previous frame, normalized by the box diagonal. Fallback when torso
        keypoints are occluded. Returns (motion, still); kept warm every detected
        frame so it's ready the instant keypoints drop out.
        """
        x1, y1, x2, y2 = bbox
        diag = math.hypot(x2 - x1, y2 - y1)
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float)

        if self._prev_bbox is None or diag < 1e-6:
            self._prev_bbox = bbox
            return float("nan"), False

        px1, py1, px2, py2 = self._prev_bbox
        prev_corners = np.array([[px1, py1], [px2, py1], [px2, py2], [px1, py2]], dtype=float)
        self._prev_bbox = bbox

        disp = np.linalg.norm(corners - prev_corners, axis=1).mean()
        norm = float(disp / diag)
        self._bbox_motion_hist.append(norm)

        if len(self._bbox_motion_hist) < self._bbox_motion_hist.maxlen:
            return norm, False
        still = float(np.mean(self._bbox_motion_hist)) < self.cfg.bbox_motion_thresh
        return norm, still

    def update_motion(self, kpts: np.ndarray, bbox: tuple) -> tuple:
        """
        Mean displacement of confidently-tracked keypoints since the previous
        frame, normalized by the bbox diagonal (scale-invariant). Returns
        (motion, still, micro_motion, micro_still):
          - still       : MEAN over the window < motion_thresh (the loose gate)
          - micro_motion: PEAK over the window
          - micro_still : PEAK < micro_motion_thresh (the tight F1 gate that
                          rejects awake-but-low-motion subjects)
        'still'/'micro_still' are only meaningful once the window is full.
        """
        x1, y1, x2, y2 = bbox
        diag = math.hypot(x2 - x1, y2 - y1)

        if self._prev_kpts is None or diag < 1e-6:
            self._prev_kpts = kpts
            return float("nan"), False, float("nan"), False

        prev = self._prev_kpts
        mask = (
            (kpts[:, 2] >= self.cfg.keypoint_conf_thresh)
            & (prev[:, 2] >= self.cfg.keypoint_conf_thresh)
        )
        self._prev_kpts = kpts

        if not np.any(mask):
            self._motion_hist.clear()        # no shared landmarks -> can't trust stillness
            return float("nan"), False, float("nan"), False

        disp = np.linalg.norm(kpts[mask, :2] - prev[mask, :2], axis=1).mean()
        norm = float(disp / diag)
        self._motion_hist.append(norm)

        if len(self._motion_hist) < self._motion_hist.maxlen:
            return norm, False, float("nan"), False    # window not full yet

        still = float(np.mean(self._motion_hist)) < self.cfg.motion_thresh
        peak = float(np.max(self._motion_hist))
        micro_still = peak < self.cfg.micro_motion_thresh
        return norm, still, peak, micro_still


# --------------------------------------------------------------------------- #
# 3b. POSE GATEKEEPER  (model wrapper + multi-person posture/stillness)
# --------------------------------------------------------------------------- #
def extract_ultralytics_detections(result) -> list:
    """Turn one Ultralytics `Results` (from `model.track`) into the backend-neutral
    `[(track_id, box_xyxy, keypoints[17,3]), ...]` that `PoseGatekeeper.ingest`
    consumes. Empty list when nobody is detected. When the tracker hasn't assigned
    IDs yet, falls back to per-frame index IDs."""
    if (result.boxes is None or len(result.boxes) == 0
            or result.keypoints is None or result.keypoints.data is None):
        return []
    boxes = result.boxes.xyxy.cpu().numpy()           # (N, 4)
    kpts_all = result.keypoints.data.cpu().numpy()    # (N, 17, 3)
    if result.boxes.id is not None:
        ids = result.boxes.id.int().cpu().tolist()
    else:
        ids = list(range(len(boxes)))                 # tracker not ready -> index ids
    return [(int(tid), boxes[i], kpts_all[i]) for i, tid in enumerate(ids)]


class PoseGatekeeper:
    """
    Wraps the YOLO pose model with ByteTrack and turns raw output into a list of
    per-person `FrameMetrics` (one per tracked person). Maintains a `TrackState`
    per track ID; prunes IDs unseen for `track_max_lost_sec`.

    Two backends share the `ingest()` core (see its docstring): the OpenCV
    `evaluate(frame)` path here, and a DeepStream nvtracker probe in
    `sleep_deepstream.py`. Build model-less (`model_path=None`) for the latter.
    """

    def __init__(self, model_path: str, cfg: HeuristicConfig, fps: float, conf: float = 0.4):
        self.cfg = cfg
        self.conf = conf
        self.fps = fps
        # model_path=None -> no model loaded: the DeepStream backend feeds
        # detections straight into ingest() and never calls evaluate().
        if model_path:
            if YOLO is None:
                raise ImportError(
                    "ultralytics not installed. Run: pip install ultralytics opencv-python")
            self.model = YOLO(model_path)
        else:
            self.model = None
        self.stillness_window = max(2, round(cfg.stillness_window_sec * fps))
        self.frames_max_lost = max(1, round(cfg.track_max_lost_sec * fps))
        self.tracks: dict = {}               # track_id -> TrackState
        self.frame_count = 0

    def _track_state(self, tid: int) -> TrackState:
        ts = self.tracks.get(tid)
        if ts is None:
            ts = TrackState(self.cfg, self.fps)
            self.tracks[tid] = ts
        return ts

    def _evaluate_person(self, ts: TrackState, box: np.ndarray,
                         kpts: np.ndarray, tid: int) -> FrameMetrics:
        """Posture + stillness for one tracked person, advancing its state machine."""
        x1, y1, x2, y2 = box
        bbox = (float(x1), float(y1), float(x2), float(y2))
        kpts = ts.smooth(kpts)               # jitter kill before posture/motion math

        m = FrameMetrics(detected=True, bbox=bbox, keypoints=kpts, track_id=tid)
        m.aspect_ratio = bbox_aspect_ratio(x1, y1, x2, y2)

        # Keep the bbox-stillness track warm so it's ready if keypoints drop out.
        bbox_motion, bbox_still = ts.update_bbox_motion(bbox)

        need = [KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, KP_LEFT_HIP, KP_RIGHT_HIP]
        if np.any(kpts[need, 2] < self.cfg.keypoint_conf_thresh):
            # Torso covered -> bbox-only fallback; flag occluded so the state holds.
            m.reason = "occluded (torso covered) - bbox fallback"
            m.occluded = True
            ts.reset_kpt_motion()            # keypoint posture/motion gone; keep bbox track
            m.horizontal = m.aspect_ratio > self.cfg.aspect_ratio_thresh
            m.motion, m.still = bbox_motion, bbox_still
            m.micro_still = True             # no keypoint micro signal -> don't block the hold
            m.sleep_evidence = m.horizontal and m.still
        else:
            shoulder_mid = midpoint(kpts[KP_LEFT_SHOULDER, :2], kpts[KP_RIGHT_SHOULDER, :2])
            hip_mid = midpoint(kpts[KP_LEFT_HIP, :2], kpts[KP_RIGHT_HIP, :2])
            m.spinal_angle = spinal_angle_deg(shoulder_mid, hip_mid)
            m.horizontal = is_horizontal_posture(m.aspect_ratio, m.spinal_angle, self.cfg)
            m.motion, m.still, m.micro_motion, m.micro_still = ts.update_motion(kpts, bbox)
            m.sleep_evidence = m.horizontal and m.still and m.micro_still

        # Fold the micro-motion gate into the stillness signal that drives state.
        still_for_state = m.still and m.micro_still
        m.state = ts.tracker.update(True, m.horizontal, still_for_state, m.occluded)
        tr = ts.tracker
        m.changed = tr.changed
        m.sleep_streak = tr.sleep_streak
        m.restless_streak = tr.restless_streak
        m.upright_streak = tr.upright_streak
        m.absent_streak = tr.absent_streak
        return m

    # -- backend-agnostic core --------------------------------------------- #
    def ingest(self, detections: list) -> list:
        """
        The backend-agnostic heart: given this frame's already-tracked detections
        as a list of `(track_id, box_xyxy, keypoints)` tuples — where `box` is
        (x1,y1,x2,y2) and `keypoints` is a (17,3) array of pixel xy + conf —
        advance every per-person state machine and return a list of `FrameMetrics`
        (largest box first). Empty `detections` => empty list (an empty scene).
        Prunes track IDs unseen for `track_max_lost_sec`.

        BOTH backends feed this identical logic:
          - OpenCV/Ultralytics: `evaluate(frame)` runs `model.track` then calls this.
          - DeepStream: an nvtracker buffer probe reads NvDsObjectMeta (track id +
            bbox) and the pose keypoint meta, then calls this (sleep_deepstream.py).
        Keeping the sleep logic here — not in either I/O path — is what lets the
        same `_test_logic.py` cover both deployments.
        """
        self.frame_count += 1
        out = []
        seen = set()
        for tid, box, kpts in detections:
            tid = int(tid)
            ts = self._track_state(tid)
            ts.last_seen = self.frame_count
            box = np.asarray(box, dtype=float)
            kpts = np.asarray(kpts, dtype=float)
            out.append(self._evaluate_person(ts, box, kpts, tid))
            seen.add(tid)

        # Advance & prune tracks not seen this frame.
        for tid, ts in list(self.tracks.items()):
            if tid in seen:
                continue
            ts.tracker.update(False)         # absence -> its own PASSIVE/hold logic
            ts.reset_motion()
            if self.frame_count - ts.last_seen > self.frames_max_lost:
                del self.tracks[tid]

        # Largest box first -> the HUD's detailed panel tracks the nearest person.
        out.sort(key=lambda m: -((m.bbox[2] - m.bbox[0]) * (m.bbox[3] - m.bbox[1])))
        return out

    # -- OpenCV / Ultralytics backend -------------------------------------- #
    def evaluate(self, frame: np.ndarray) -> list:
        """
        OpenCV backend: run tracked pose estimation on one frame and feed the
        detections into `ingest`. Returns a list of per-person FrameMetrics
        (empty when nobody is detected).
        """
        if self.model is None:
            raise RuntimeError("evaluate() needs a loaded YOLO model; this "
                               "gatekeeper was built model-less (DeepStream backend). "
                               "Call ingest(detections) instead.")
        result = self.model.track(frame, conf=self.conf, persist=True, verbose=False)[0]
        return self.ingest(extract_ultralytics_detections(result))


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #
SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),          # arms
    (5, 6), (5, 11), (6, 12), (11, 12),       # torso
    (11, 13), (13, 15), (12, 14), (14, 16),   # legs
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6),  # head/neck
]


def draw_skeleton(frame: np.ndarray, kpts: np.ndarray, conf_thresh: float) -> None:
    """Draw keypoints and skeleton edges above the confidence threshold."""
    for x, y, c in kpts:
        if c >= conf_thresh:
            cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1)
    for a, b in SKELETON:
        if kpts[a, 2] >= conf_thresh and kpts[b, 2] >= conf_thresh:
            pa = (int(kpts[a, 0]), int(kpts[a, 1]))
            pb = (int(kpts[b, 0]), int(kpts[b, 1]))
            cv2.line(frame, pa, pb, (255, 180, 0), 2)


STATE_COLOR = {
    SleepStateTracker.SLEEPING: (0, 0, 255),     # red
    SleepStateTracker.AWAKE: (0, 200, 0),        # green
    SleepStateTracker.PASSIVE: (150, 150, 150),  # gray (idle/empty)
}


def draw_hud(frame: np.ndarray, persons: list) -> None:
    """Draw a colored box + id/state label for every tracked person, and a
    detailed metrics panel for the nearest one (persons[0], largest box)."""
    for m in persons:
        color = STATE_COLOR.get(m.state, (0, 200, 0))
        if m.bbox is not None:
            x1, y1, x2, y2 = (int(v) for v in m.bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID{m.track_id}:{m.state}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if not persons:
        cv2.rectangle(frame, (0, 0), (380, 30), (0, 0, 0), -1)
        cv2.putText(frame, "STATUS: PASSIVE (no person)", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, STATE_COLOR[SleepStateTracker.PASSIVE], 2)
        return

    m = persons[0]
    color = STATE_COLOR.get(m.state, (0, 200, 0))
    cv2.rectangle(frame, (0, 0), (380, 210), (0, 0, 0), -1)
    motion_str = "n/a" if math.isnan(m.motion) else f"{m.motion:.4f}"
    if m.occluded:
        motion_str += " (bbox)"
    micro_str = "n/a" if math.isnan(m.micro_motion) else f"{m.micro_motion:.4f}"
    lines = [
        f"STATUS: ID{m.track_id} {m.state}  ({len(persons)} ppl)",
        f"Aspect Ratio : {m.aspect_ratio:.2f}",
        f"Spinal Angle : {m.spinal_angle:.1f} deg",
        f"Horizontal   : {m.horizontal}",
        f"Motion/Still : {motion_str} / {m.still}",
        f"MicroPk/Quiet: {micro_str} / {m.micro_still}",
        f"SleepEvidence: {m.sleep_evidence}",
        f"sleep/wake strk: {m.sleep_streak}/{max(m.upright_streak, m.restless_streak)}",
    ]
    if m.reason:
        lines.append(f"note: {m.reason}")

    y = 24
    for i, text in enumerate(lines):
        c = color if i == 0 else (240, 240, 240)
        scale = 0.7 if i == 0 else 0.5
        cv2.putText(frame, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, c, 2)
        y += 23


# --------------------------------------------------------------------------- #
# JSON Lines logging (one record per frame; analyse/calibrate offline)
# --------------------------------------------------------------------------- #
def frame_record(metrics: FrameMetrics, fps: float, frame_index: int) -> dict:
    """Flatten one person's per-frame state into a JSON-serializable dict.
    NaN -> None. Coerces numpy scalars (YOLO returns float32/bool_) to native
    types so json.dumps never chokes. One record per person per frame; the
    `track_id` field disambiguates rows when multiple people are present."""
    motion = None if math.isnan(metrics.motion) else round(float(metrics.motion), 5)
    micro = None if math.isnan(metrics.micro_motion) else round(float(metrics.micro_motion), 5)
    return {
        "frame": int(frame_index),
        "t": round(frame_index / fps, 3),             # video-time seconds
        "track_id": metrics.track_id,
        "state": metrics.state,
        "changed": bool(metrics.changed),
        "detected": bool(metrics.detected),
        "aspect_ratio": round(float(metrics.aspect_ratio), 3),
        "spinal_angle": round(float(metrics.spinal_angle), 1),
        "horizontal": bool(metrics.horizontal),
        "motion": motion,
        "still": bool(metrics.still),
        "micro_motion": micro,
        "micro_still": bool(metrics.micro_still),
        "occluded": bool(metrics.occluded),
        "sleep_evidence": bool(metrics.sleep_evidence),
        "sleep_streak": int(metrics.sleep_streak),
        "restless_streak": int(metrics.restless_streak),
        "upright_streak": int(metrics.upright_streak),
        "absent_streak": int(metrics.absent_streak),
        "reason": metrics.reason or None,
    }


class JsonlLogger:
    """Append-one-JSON-object-per-line. Flushes periodically so a crash keeps data."""

    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "w", encoding="utf-8")
        self.count = 0

    def write(self, record: dict) -> None:
        self.f.write(json.dumps(record) + "\n")
        self.count += 1
        if self.count % 30 == 0:
            self.f.flush()

    def close(self) -> None:
        try:
            self.f.flush()
            self.f.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# 4. MAIN VIDEO LOOP
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Low-compute sleep-state detector")
    p.add_argument("--source", default=None,
                   help="Video file path, webcam index, or RTSP URL. A bare filename is "
                        "resolved under inputs/. Omit to batch-process EVERY video in inputs/ "
                        "(per-video logs auto-written to outputs/). Use '0' for webcam.")
    p.add_argument("--model", default="yolo26s-pose.pt",
                   help="Ultralytics pose model (yolo26s-pose.pt default; n/m/l/x or yolo11*-pose "
                        "also work). 's' chosen: nano was blind on real CCTV/blanket footage.")
    p.add_argument("--conf", type=float, default=0.25,
                   help="Detection confidence threshold (0.25 default; lowered from 0.4 after "
                        "real footage — small/occluded CCTV subjects need the recall)")
    p.add_argument("--fps", type=float, default=0.0,
                   help="Override source FPS (0 = auto-detect, fallback 30)")
    p.add_argument("--no-display", action="store_true",
                   help="Run headless (no cv2 window)")
    p.add_argument("--no-smoothing", action="store_true",
                   help="Disable One-Euro keypoint smoothing (A/B against raw)")
    p.add_argument("--ref-angle", type=float, default=None, metavar="DEG",
                   help="Bed/lie axis angle in the image (deg). Judge 'lying' relative to this "
                        "instead of the horizontal — the per-camera F3/F4 angle fix.")
    p.add_argument("--no-wide-box", action="store_true",
                   help="Drop the wide-bbox requirement for 'horizontal'. Use on angled/overhead "
                        "CCTV where a lying body's box is not wide (foreshortening / fetal curl).")
    p.add_argument("--auto-ref", action="store_true",
                   help="Auto-estimate the lie/reference axis from a first pass over each file "
                        "(implies --no-wide-box). Removes manual --ref-angle. Assumes the subject "
                        "is mostly lying; explicit --ref-angle overrides. File sources only.")
    p.add_argument("--log", default=None, metavar="PATH",
                   help="Write per-frame metrics to a JSON Lines file. A bare filename lands "
                        "in outputs/. In batch mode logs are auto-named per video under outputs/.")
    p.add_argument("--rtsp", action="store_true", default=RTSP_MODE,
                   help="Treat --source as a live RTSP/network stream "
                        "(low-latency buffer + auto-reconnect). Default from RTSP_MODE.")
    return p.parse_args()


def open_source(source: str, rtsp: bool = False) -> cv2.VideoCapture:
    """Open a webcam index, video file path, or RTSP URL."""
    cap = cv2.VideoCapture(int(source)) if source.isdigit() else cv2.VideoCapture(source)
    if rtsp:
        # Keep only the newest frame so we never process a stale backlog (F9).
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    return cap


def reconnect_source(source: str) -> Optional[cv2.VideoCapture]:
    """
    Retry opening an RTSP stream with backoff. Returns an opened capture, or
    None if the attempt budget (RTSP_MAX_RECONNECT_ATTEMPTS, 0 = forever) is
    exhausted.
    """
    attempt = 0
    while True:
        attempt += 1
        time.sleep(RTSP_RECONNECT_BACKOFF_SEC)
        print(f"[rtsp] reconnect attempt {attempt} -> {source}")
        try:
            return open_source(source, rtsp=True)
        except RuntimeError:
            if RTSP_MAX_RECONNECT_ATTEMPTS and attempt >= RTSP_MAX_RECONNECT_ATTEMPTS:
                print("[rtsp] giving up after max attempts.")
                return None


def resolve_fps(cap: cv2.VideoCapture, override: float) -> float:
    """Pick FPS: explicit override > source property > 30.0 fallback."""
    if override and override > 0:
        return override
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or math.isnan(fps):
        print("[warn] FPS unavailable from source; defaulting to 30.0")
        return 30.0
    return float(fps)


def compute_measured_fps(n_frames: int, elapsed_sec: float, fallback: float = 30.0,
                         lo: float = 1.0, hi: float = 120.0) -> float:
    """Frame rate from a warmup sample (count / wall-clock seconds). RTSP
    CAP_PROP_FPS is frequently wrong or absent, but every seconds->frames window
    conversion depends on a real FPS, so live streams must measure it. Returns
    `fallback` on a degenerate sample (too few frames / no elapsed time / NaN);
    otherwise clamps a plausible value into [lo, hi]. Pure -> unit-testable."""
    if n_frames < 2 or elapsed_sec <= 0:
        return fallback
    fps = n_frames / elapsed_sec
    if math.isnan(fps):
        return fallback
    return float(min(max(fps, lo), hi))


def read_with_retries(cap, retries: int):
    """Pull one frame, tolerating transient single-frame drops. A live stream
    occasionally returns a bad read that recovers on the very next pull; only a
    sustained failure means the link is actually gone. Re-reads up to `retries`
    extra times before giving up. Returns (ok, frame). Pure of the loop ->
    unit-testable with a fake capture."""
    ok, frame = cap.read()
    for _ in range(retries):
        if ok:
            return True, frame
        ok, frame = cap.read()
    return (True, frame) if ok else (False, None)


def measure_stream_fps(cap, warmup_frames: int, fallback: float) -> float:
    """Grab `warmup_frames` off a live capture, timing them on the wall clock, to
    recover the true frame rate (CAP_PROP_FPS lies on RTSP). Uses grab() so the
    warmup also drains any buffered backlog. Returns the measured fps."""
    t0 = time.time()
    got = 0
    for _ in range(warmup_frames):
        if not cap.grab():
            break
        got += 1
    elapsed = time.time() - t0
    fps = compute_measured_fps(got, elapsed, fallback)
    print(f"[rtsp] measured {fps:.1f} fps over {got} warmup frame(s) "
          f"({elapsed:.2f}s); ignoring CAP_PROP_FPS.")
    return fps


def resolve_source(source: str, rtsp: bool) -> str:
    """Resolve a --source value. A bare filename is looked up under inputs/;
    webcam indices and RTSP URLs pass through untouched."""
    if rtsp or source.isdigit():
        return source
    p = Path(source)
    if p.exists():
        return str(p)
    candidate = INPUT_DIR / source
    if candidate.exists():
        return str(candidate)
    return source                            # let open_source raise a clear error


def resolve_log_path(log: Optional[str]) -> Optional[str]:
    """A bare --log filename lands in outputs/; an explicit path is honored as-is."""
    if not log:
        return None
    if os.path.dirname(log):                 # caller gave a directory -> respect it
        return log
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return str(OUTPUT_DIR / log)


def list_input_videos() -> list:
    """Every video file in inputs/, sorted by name."""
    if not INPUT_DIR.exists():
        return []
    return sorted(p for p in INPUT_DIR.iterdir()
                  if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def calibrate_reference(source: str, args: argparse.Namespace,
                        cfg: HeuristicConfig) -> Optional[float]:
    """
    First pass over a file source: run pose on every frame and collect the spine
    angles of detected, non-occluded frames, then return their circular-mean
    orientation as the lie/reference axis. Prefers **still** frames — a still
    subject is the one actually lying, so upright/moving frames (which would
    skew the axis) are excluded; falls back to all detected frames only if too
    few still ones exist. Returns None if too few usable frames. File sources
    only — a live stream can't be pre-scanned.
    """
    try:
        cap = open_source(source, rtsp=False)
    except RuntimeError as exc:
        print(exc)
        return None
    fps = resolve_fps(cap, args.fps)
    gk = PoseGatekeeper(args.model, cfg, fps, conf=args.conf)
    still_angles, all_angles = [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            try:
                persons = gk.evaluate(frame)
            except Exception:
                continue
            if not persons:
                continue
            m = persons[0]                   # largest person = the subject to calibrate on
            if m.detected and not m.occluded:
                all_angles.append(float(m.spinal_angle))
                if m.still:
                    still_angles.append(float(m.spinal_angle))
    finally:
        cap.release()

    if len(still_angles) >= 10:
        angles, basis = still_angles, "still"
    elif len(all_angles) >= 10:
        angles, basis = all_angles, "all-detected (too few still)"
    else:
        print(f"[calib] only {len(all_angles)} usable frames "
              f"({len(still_angles)} still); keeping side-on default.")
        return None
    ref = circular_mean_deg(angles)
    if ref is None:
        print("[calib] spine angles cancel out (no dominant axis); keeping side-on default.")
        return None
    print(f"[calib] auto reference axis = {ref:.1f} deg from {len(angles)} {basis} frames")
    return ref


def cfg_for_source(source: str, args: argparse.Namespace,
                   base_cfg: HeuristicConfig) -> HeuristicConfig:
    """Per-source config. With --auto-ref (and no explicit --ref-angle), estimate
    the reference axis from a calibration pass and switch to angled-view posture
    (implies dropping the wide-box gate). Webcam/RTSP can't be pre-scanned."""
    if (not args.auto_ref or args.ref_angle is not None
            or args.rtsp or source.isdigit()):
        return base_cfg
    ref = calibrate_reference(source, args, base_cfg)
    if ref is None:
        return base_cfg
    return replace(base_cfg, reference_angle_deg=ref, require_wide_box=False)


def process_source(source: str, args: argparse.Namespace, cfg: HeuristicConfig,
                   log_path: Optional[str], display: bool) -> int:
    """Open one source, run the detection loop to completion, clean up. Each
    source gets a fresh gatekeeper + tracker so motion/state never bridge videos."""
    try:
        cap = open_source(source, rtsp=args.rtsp)
    except RuntimeError as exc:
        print(exc)
        return 1

    # RTSP CAP_PROP_FPS is unreliable -> measure off the wall clock (unless the
    # user pinned --fps). File/webcam keep the property-based resolve.
    if args.rtsp and not (args.fps and args.fps > 0):
        fps = measure_stream_fps(cap, RTSP_FPS_WARMUP_FRAMES, 30.0)
    else:
        fps = resolve_fps(cap, args.fps)
    gatekeeper = PoseGatekeeper(args.model, cfg, fps, conf=args.conf)
    probe = SleepStateTracker(cfg, fps)     # only to print the frame-count thresholds
    logger = JsonlLogger(log_path) if log_path else None

    mode = "RTSP live" if args.rtsp else "file/webcam"
    print(
        f"Detector running [{mode}] {source} @ {fps:.1f} fps | "
        f"sleep>={probe.frames_to_sleep}f, "
        f"wake posture>={probe.frames_wake_posture}f / motion>={probe.frames_wake_motion}f, "
        f"stillness window={gatekeeper.stillness_window}f"
        f"{' | logging -> ' + log_path if logger else ''}. "
        f"Press 'q' to quit."
    )

    spine_samples = []      # spine angles of the nearest non-occluded person -> calibration hint
    try:
        while True:
            if args.rtsp:
                # Tolerate single-frame glitches before tearing down the link.
                ok, frame = read_with_retries(cap, RTSP_TRANSIENT_READ_RETRIES)
            else:
                ok, frame = cap.read()
            if not ok:
                if not args.rtsp:
                    print("End of stream / cannot read frame.")
                    break
                # Live stream: reads still failing after retries -> reconnect, don't quit.
                print("[rtsp] read failed; reconnecting...")
                cap.release()
                cap = reconnect_source(source)
                if cap is None:
                    break
                continue

            # --- per-frame evaluation (defensive); one FrameMetrics per person ---
            try:
                persons = gatekeeper.evaluate(frame)
            except Exception as exc:  # never let one bad frame kill the loop
                print(f"[warn] evaluation failed on a frame: {exc}")
                persons = []
            fi = gatekeeper.frame_count

            if persons and not persons[0].occluded:
                spine_samples.append(persons[0].spinal_angle)

            # --- per-person state transitions ---
            for m in persons:
                if m.changed:
                    print(f"[track {m.track_id}] -> {m.state} (frame {fi})")

            # --- per-frame JSON log (one row per person; a synthetic empty-scene row) ---
            if logger is not None:
                if persons:
                    for m in persons:
                        logger.write(frame_record(m, fps, fi))
                else:
                    empty = FrameMetrics(detected=False, state=SleepStateTracker.PASSIVE,
                                         reason="no person detected")
                    logger.write(frame_record(empty, fps, fi))

            # --- visuals ---
            for m in persons:
                if m.keypoints is not None:
                    draw_skeleton(frame, m.keypoints, cfg.keypoint_conf_thresh)
            draw_hud(frame, persons)

            if display:
                cv2.imshow("Sleep Gatekeeper", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        if logger is not None:
            logger.close()
            print(f"[log] wrote {logger.count} records -> {logger.path}")
        # Calibration hint: if no reference axis is set yet, the median spine angle
        # of a lying subject is a good first value for --ref-angle (F3/F4 fix).
        if cfg.reference_angle_deg is None and spine_samples:
            med = sorted(spine_samples)[len(spine_samples) // 2]
            print(f"[calib] spine median {med:.0f} deg over {len(spine_samples)} detected "
                  f"frames. If this is a lying subject on an angled camera, try "
                  f"--ref-angle {med:.0f} --no-wide-box.")

    return 0


def main() -> int:
    args = parse_args()
    cfg = HeuristicConfig()
    if args.no_smoothing:
        cfg.smoothing_enabled = False
    if args.ref_angle is not None:
        cfg.reference_angle_deg = args.ref_angle
    if args.no_wide_box:
        cfg.require_wide_box = False
    display = not args.no_display

    # No --source: batch every video in inputs/, auto-logging to outputs/.
    if args.source is None and not args.rtsp:
        videos = list_input_videos()
        if not videos:
            print(f"No videos in {INPUT_DIR}. Drop clips there, or pass --source "
                  f"(use '0' for webcam).")
            return 1
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Batch: {len(videos)} video(s) in {INPUT_DIR} -> logs in {OUTPUT_DIR}")
        rc = 0
        for vid in videos:
            log_path = str(OUTPUT_DIR / f"{vid.stem}.jsonl")
            cfg_use = cfg_for_source(str(vid), args, cfg)   # per-video --auto-ref calibration
            rc |= process_source(str(vid), args, cfg_use, log_path, display)
        return rc

    # Explicit source (file / bare name under inputs/ / webcam index / RTSP URL).
    source = args.source if args.source is not None else "0"   # --rtsp with no source
    source = resolve_source(source, args.rtsp)
    log_path = resolve_log_path(args.log)
    cfg_use = cfg_for_source(source, args, cfg)
    return process_source(source, args, cfg_use, log_path, display)


if __name__ == "__main__":
    sys.exit(main())
