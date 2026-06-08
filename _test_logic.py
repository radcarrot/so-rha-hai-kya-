"""Offline logic tests: geometry, fps-based hysteresis, stillness. No model/camera."""
import math
import numpy as np
import sleep_gatekeeper as sg

cfg = sg.HeuristicConfig()

# --- geometry ---
assert abs(sg.bbox_aspect_ratio(0, 0, 200, 100) - 2.0) < 1e-9
assert sg.bbox_aspect_ratio(0, 0, 100, 0) == 0.0          # degenerate height
# upright torso (shoulders above hips) -> ~90 deg
ang_up = sg.spinal_angle_deg(np.array([100, 50]), np.array([100, 200]))
assert 88 <= ang_up <= 92, ang_up
# lying torso (horizontal) -> ~0 deg
ang_flat = sg.spinal_angle_deg(np.array([50, 100]), np.array([200, 100]))
assert ang_flat < 5, ang_flat
# horizontal posture needs BOTH wide box AND flat spine
assert sg.is_horizontal_posture(2.0, 5.0, cfg) is True
assert sg.is_horizontal_posture(2.0, 90.0, cfg) is False   # upright spine
assert sg.is_horizontal_posture(0.5, 5.0, cfg) is False     # tall box
# circular alignment: line orientation is mod-180
assert sg.angle_aligned(5.0, 0.0, 25.0) is True
assert sg.angle_aligned(175.0, 0.0, 25.0) is True           # wraps past 180
assert sg.angle_aligned(90.0, 0.0, 25.0) is False
assert sg.angle_aligned(129.0, 130.0, 25.0) is True         # near a tilted bed axis
# reference-axis posture (F3/F4 angle fix): the real clip case (tall box, ~130 deg spine)
import dataclasses as _dc
cfg_ang = _dc.replace(cfg, reference_angle_deg=130.0, require_wide_box=False)
assert sg.is_horizontal_posture(0.62, 129.0, cfg_ang) is True   # angled lie now reads horizontal
assert sg.is_horizontal_posture(0.62, 129.0, cfg) is False      # ...but not under the side-on default
assert sg.is_horizontal_posture(0.62, 90.0, cfg_ang) is False   # sat up (perp to bed) still not lying
# circular mean (auto-ref axis estimate): mod-180, so it wraps like line orientations
assert abs(sg.circular_mean_deg([128, 129, 131, 132]) - 130.0) < 1.0
wrap = sg.circular_mean_deg([179, 1, 0, 178])                    # cluster straddling 0/180
assert wrap < 2.0 or wrap > 178.0, wrap
assert abs(sg.circular_mean_deg([10, 190]) - 10.0) < 1e-6        # mod-180: 190 == 10
assert abs(sg.circular_mean_deg([10, 10, 10]) - 10.0) < 1e-6
print("geometry OK")

# update() signature: update(detected, horizontal, still)
SLEEP = dict(detected=True, horizontal=True, still=True)    # sleep-evidence frame
TURN = dict(detected=True, horizontal=True, still=False)    # lying but moving (turning)
SITUP = dict(detected=True, horizontal=False, still=False)  # posture broken (sat up)
ABSENT = dict(detected=False)
# occluded (torso covered, e.g. blanket): posture/still are bbox-fallback estimates
COVERED_STILL = dict(detected=True, horizontal=True, still=True, occluded=True)
COVERED_UP = dict(detected=True, horizontal=False, still=False, occluded=True)
COVERED_THRASH = dict(detected=True, horizontal=True, still=False, occluded=True)
AW, SL, PA = sg.SleepStateTracker.AWAKE, sg.SleepStateTracker.SLEEPING, sg.SleepStateTracker.PASSIVE


def drive_to_sleep(tr):
    for _ in range(tr.frames_to_sleep):
        tr.update(**SLEEP)
    assert tr.state == SL


# --- fps -> frame conversion ---
t = sg.SleepStateTracker(cfg, fps=30.0)
assert t.frames_to_sleep == round(cfg.sleep_confirm_sec * 30)
assert t.frames_wake_posture == round(cfg.wake_posture_sec * 30)
assert t.frames_wake_motion == round(cfg.wake_motion_sec * 30)
assert t.frames_to_passive == round(cfg.passive_confirm_sec * 30)
t60 = sg.SleepStateTracker(cfg, fps=60.0)
assert t60.frames_to_sleep == round(cfg.sleep_confirm_sec * 60)  # same secs, 2x frames => portable
assert t60.frames_to_sleep == 2 * t.frames_to_sleep
print("fps conversion OK")

# --- hysteresis: AWAKE -> SLEEPING after frames_to_sleep evidence frames ---
t = sg.SleepStateTracker(cfg, fps=30.0)
for _ in range(t.frames_to_sleep - 1):
    assert t.update(**SLEEP) == AW
assert t.update(**SLEEP) == SL                  # crossing frame flips
print("hysteresis OK")

# --- streak reset: evidence interrupted resets sleep streak ---
t = sg.SleepStateTracker(cfg, fps=30.0)
for _ in range(5):
    t.update(**SLEEP)
t.update(**TURN)                # break (still=False)
assert t.sleep_streak == 0
print("streak reset OK")

# --- transition flag: tracker.changed True only on the flip frame ---
t = sg.SleepStateTracker(cfg, fps=30.0)
flips = sum(1 for _ in range(t.frames_to_sleep) if (t.update(**SLEEP) or True) and t.changed)
assert flips == 1 and t.state == SL
t.update(**SLEEP)
assert t.changed is False        # no flip while staying SLEEPING
print("transition flag OK")

# --- turning over does NOT wake: restless < wake_motion then settles -> stays SLEEPING ---
t = sg.SleepStateTracker(cfg, fps=30.0)
drive_to_sleep(t)
for _ in range(t.frames_wake_motion - 1):       # turn for just under the motion tolerance
    assert t.update(**TURN) == SL
t.update(**SLEEP)                               # settle back to still
assert t.restless_streak == 0                   # tolerance reset
for _ in range(t.frames_wake_motion - 1):       # turn again, still under threshold
    assert t.update(**TURN) == SL
print("turning-tolerated OK")

# --- prolonged restless (no posture change) eventually wakes ---
t = sg.SleepStateTracker(cfg, fps=30.0)
drive_to_sleep(t)
for _ in range(t.frames_wake_motion - 1):
    assert t.update(**TURN) == SL
assert t.update(**TURN) == AW                   # crosses wake_motion -> AWAKE
print("prolonged-motion wakes OK")

# --- sitting up (posture change) wakes faster, via the posture path ---
t = sg.SleepStateTracker(cfg, fps=30.0)
drive_to_sleep(t)
for _ in range(t.frames_wake_posture - 1):
    assert t.update(**SITUP) == SL
assert t.update(**SITUP) == AW                  # crosses wake_posture -> AWAKE
assert t.frames_wake_posture < t.frames_wake_motion   # posture path is the faster one
print("sit-up wakes OK")

# --- woken but still lying: goes still again -> re-sleeps after full confirm ---
t = sg.SleepStateTracker(cfg, fps=30.0)
drive_to_sleep(t)
for _ in range(t.frames_wake_motion):           # restless enough to wake
    t.update(**TURN)
assert t.state == AW
for _ in range(t.frames_to_sleep - 1):          # now lies still again
    assert t.update(**SLEEP) == AW
assert t.update(**SLEEP) == SL                  # full re-confirm -> SLEEPING
print("re-sleep OK")

# --- PASSIVE: sustained no-person -> PASSIVE; brief absence holds; return -> AWAKE ---
t = sg.SleepStateTracker(cfg, fps=30.0)
drive_to_sleep(t)
for _ in range(t.frames_to_passive - 1):        # brief dropout must NOT change state
    t.update(**ABSENT)
assert t.state == SL, t.state
assert t.update(**ABSENT) == PA                 # threshold crossed -> PASSIVE
assert t.update(detected=True, horizontal=True, still=True) == AW  # return resumes AWAKE
assert t.sleep_streak <= 1 and t.absent_streak == 0
print("passive state OK")

# --- occlusion HOLDS SLEEPING: covered torso must not wake via the posture path ---
t = sg.SleepStateTracker(cfg, fps=30.0)
drive_to_sleep(t)
for _ in range(t.frames_wake_posture * 3):       # long covered spell, box not "horizontal"
    assert t.update(**COVERED_UP) == SL          # posture-wake suppressed under occlusion
assert t.upright_streak == 0
for _ in range(t.frames_wake_posture * 2):       # covered + still box -> calm, still SLEEPING
    assert t.update(**COVERED_STILL) == SL
print("occlusion holds sleep OK")

# --- occlusion still wakes on genuine thrashing (covered but clearly moving) ---
t = sg.SleepStateTracker(cfg, fps=30.0)
drive_to_sleep(t)
for _ in range(t.frames_wake_motion - 1):
    assert t.update(**COVERED_THRASH) == SL
assert t.update(**COVERED_THRASH) == AW          # motion path still reachable when covered
print("occlusion thrash wakes OK")

# --- can ENTER sleep while occluded: wide+static covered box is bbox sleep-evidence ---
t = sg.SleepStateTracker(cfg, fps=30.0)
for _ in range(t.frames_to_sleep - 1):
    assert t.update(**COVERED_STILL) == AW
assert t.update(**COVERED_STILL) == SL
print("occlusion enters sleep OK")

# --- per-person stillness via TrackState (no model load) ---
# fps=2 with stillness_window_sec=2.0 => window of 4 frames
ts = sg.TrackState(cfg, fps=2.0)
ts._smoother = None          # isolate motion logic from smoothing
assert ts._motion_hist.maxlen == 4

bbox = (0.0, 0.0, 100.0, 100.0)   # diag ~141.4
# 17 keypoints all confident, fixed position => zero motion
still_kpts = np.tile([50.0, 50.0, 0.9], (17, 1))
m, s, mm, ms = ts.update_motion(still_kpts, bbox)   # first call seeds prev (no append)
assert math.isnan(m) and s is False
for _ in range(4):                                  # 4 appends fill window of 4
    m, s, mm, ms = ts.update_motion(still_kpts, bbox)
assert s is True, (m, s)                             # window full + low motion => still
assert ms is True                                   # zero motion => micro-quiet too
# now jolt one frame: big displacement => motion spikes, mean exceeds thresh
moved = np.tile([90.0, 90.0, 0.9], (17, 1))
m, s, mm, ms = ts.update_motion(moved, bbox)
assert m > cfg.motion_thresh and s is False, (m, s)
print("stillness OK")

# --- micro-motion gate (F1): mean-still but spiky motion is NOT sleep ---
# sustained per-frame motion ~0.015: below the 0.03 mean gate, above the 0.01 micro gate
ts_mm = sg.TrackState(cfg, fps=2.0)
ts_mm._smoother = None
step = 0.015 * math.hypot(100.0, 100.0)             # px/frame -> normalized motion ~0.015
base_kp = np.tile([50.0, 50.0, 0.9], (17, 1))
ts_mm.update_motion(base_kp.copy(), bbox)           # seed
ms_last = None
for k in range(1, 6):
    p = base_kp.copy()
    p[:, 0] += k * step
    m, s, mm, ms_last = ts_mm.update_motion(p, bbox)
assert s is True, (m, s)                             # mean below motion_thresh => "still"
assert ms_last is False                              # ...but peak trips micro gate => not sleep
assert mm > cfg.micro_motion_thresh
print("micro-motion gate OK")

# --- bbox-fallback stillness: static box -> still, jolted box -> motion spike ---
ts._prev_bbox = None
ts._bbox_motion_hist.clear()
m, s = ts.update_bbox_motion(bbox)                # seed prev (no append)
assert math.isnan(m) and s is False
for _ in range(4):                                # static box fills window
    m, s = ts.update_bbox_motion(bbox)
assert s is True, (m, s)                          # window full + low motion => still
moved_bbox = (40.0, 40.0, 140.0, 140.0)           # box shifted +40px
m, s = ts.update_bbox_motion(moved_bbox)
assert m > cfg.bbox_motion_thresh and s is False, (m, s)
print("bbox stillness OK")

# --- occlusion reset keeps bbox track; full reset clears both ---
ts.update_motion(still_kpts, bbox)
ts.update_bbox_motion(bbox)
ts.reset_kpt_motion()                             # occlusion: keypoints gone, box continues
assert ts._prev_kpts is None and len(ts._motion_hist) == 0
assert ts._prev_bbox is not None                  # bbox track survived
ts.reset_motion()                                 # full track gap clears everything
assert ts._prev_bbox is None and len(ts._bbox_motion_hist) == 0
print("reset-on-loss OK")

# --- two TrackStates are independent (multi-person, F8) ---
ta = sg.TrackState(cfg, fps=2.0); ta._smoother = None
tb = sg.TrackState(cfg, fps=2.0); tb._smoother = None
for _ in range(5):
    ta.update_motion(still_kpts, bbox)            # A: still
    tb.update_motion(np.tile([float(np.random.randint(0, 99)), 50.0, 0.9], (17, 1)), bbox)  # B: jumpy
_, sa, _, _ = ta.update_motion(still_kpts, bbox)
assert sa is True                                 # A still calm despite B's motion -> no shared state
print("multi-person independence OK")

# --- One-Euro smoother ---
rng = np.random.default_rng(0)
base = np.full((17, 2), 100.0)

# (a) still subject: smoothed stream has clearly lower variance than raw jitter.
#     Uses the library default beta so we test the shipped behaviour.
sm = sg.OneEuroKeypointSmoother(fps=30.0, min_cutoff=cfg.oneeuro_min_cutoff,
                                beta=cfg.oneeuro_beta)
raws, smoothed = [], []
for _ in range(150):
    noisy = base + rng.normal(0, 2.0, size=(17, 2))   # ~2px std jitter
    raws.append(noisy)
    smoothed.append(sm(noisy))
raw_std = np.std(np.array(raws[30:]))                 # drop warm-up
sm_std = np.std(np.array(smoothed[30:]))
assert sm_std < 0.5 * raw_std, (sm_std, raw_std)
print(f"one-euro jitter reduction OK (std {raw_std:.2f} -> {sm_std:.2f})")

# (b) responsiveness: a large genuine step still propagates (not frozen)
sm2 = sg.OneEuroKeypointSmoother(fps=30.0, min_cutoff=cfg.oneeuro_min_cutoff,
                                 beta=cfg.oneeuro_beta)
for _ in range(10):
    sm2(base)                                         # settle at 100
out = base
for _ in range(5):                                    # 5 frames after a 100px jump
    out = sm2(np.full((17, 2), 200.0))
assert np.all(out > 150.0), out.min()                 # tracked most of the way
sm2.reset()
assert sm2._x_prev is None
print("one-euro responsiveness + reset OK")

# --- JSON logging: valid JSONL, NaN motion -> null, fields present ---
import json
import os
import tempfile

# frame_record(metrics, fps, frame_index): one row per person; NaN -> null
m_absent = sg.FrameMetrics(detected=False, state=PA, reason="no person detected")
rec = sg.frame_record(m_absent, 30.0, 1)
assert rec["motion"] is None and rec["micro_motion"] is None and rec["detected"] is False
assert rec["reason"] == "no person detected" and rec["state"] == PA

m_sleep = sg.FrameMetrics(detected=True, track_id=7, state=SL, aspect_ratio=1.8,
                          spinal_angle=4.0, horizontal=True, motion=0.004, still=True,
                          micro_motion=0.004, micro_still=True, sleep_evidence=True)
path = os.path.join(tempfile.gettempdir(), "_sleepdet_log_test.jsonl")
lg = sg.JsonlLogger(path)
lg.write(sg.frame_record(m_absent, 30.0, 1))
lg.write(sg.frame_record(m_sleep, 30.0, 2))
lg.close()
with open(path, encoding="utf-8") as fh:
    rows = [json.loads(line) for line in fh if line.strip()]   # parses => valid JSON
assert len(rows) == 2 and lg.count == 2
assert rows[0]["motion"] is None and rows[1]["motion"] == 0.004
assert rows[1]["sleep_evidence"] is True and rows[1]["track_id"] == 7
os.remove(path)

# numpy scalars (YOLO returns float32/bool_) must serialize, not crash json.dumps
m_np = sg.FrameMetrics(detected=np.bool_(True), aspect_ratio=np.float32(1.75),
                       spinal_angle=np.float32(3.2), horizontal=np.bool_(True),
                       motion=np.float32(0.0123), still=np.bool_(False),
                       micro_motion=np.float32(0.02), micro_still=np.bool_(False),
                       occluded=np.bool_(True), sleep_evidence=np.bool_(False))
rec_np = sg.frame_record(m_np, 30.0, 3)
json.dumps(rec_np)                                   # must not raise
assert isinstance(rec_np["aspect_ratio"], float) and isinstance(rec_np["horizontal"], bool)
assert rec_np["occluded"] is True and isinstance(rec_np["micro_motion"], float)
print("json logging OK")

# --- RTSP robustness (C2): measured fps, transient-read retry ---
# compute_measured_fps: count/elapsed, fallback on degenerate, clamp on plausible
assert sg.compute_measured_fps(0, 1.0, fallback=30.0) == 30.0     # too few frames
assert sg.compute_measured_fps(30, 0.0, fallback=30.0) == 30.0    # no elapsed time
assert abs(sg.compute_measured_fps(60, 4.0) - 15.0) < 1e-9        # 60 frames / 4s = 15 fps
assert sg.compute_measured_fps(1000, 1.0, hi=120.0) == 120.0      # implausibly fast -> clamp hi
assert sg.compute_measured_fps(1, 100.0, fallback=30.0, lo=1.0) == 30.0  # n<2 short-circuits


class _FakeCap:
    """Scripted capture: `reads` is a list of (ok, frame) tuples handed out in
    order, then sticks on the last value. Counts read() calls."""
    def __init__(self, reads):
        self._reads = list(reads)
        self.calls = 0

    def read(self):
        self.calls += 1
        return self._reads[min(self.calls - 1, len(self._reads) - 1)]


# clean first read: no retries consumed
c = _FakeCap([(True, "f0"), (True, "f1")])
ok, frame = sg.read_with_retries(c, retries=5)
assert ok is True and frame == "f0" and c.calls == 1

# transient glitch: two bad reads then good -> recovers within budget
c = _FakeCap([(False, None), (False, None), (True, "good")])
ok, frame = sg.read_with_retries(c, retries=5)
assert ok is True and frame == "good" and c.calls == 3

# sustained failure: exhausts budget -> (False, None), exactly retries+1 attempts
c = _FakeCap([(False, None)])
ok, frame = sg.read_with_retries(c, retries=5)
assert ok is False and frame is None and c.calls == 6
print("rtsp robustness OK")

# --- backend-agnostic ingest() core (DeepStream feeds the same path, no model) ---
# A model-less gatekeeper must accept pre-tracked detections and run identical logic.
gk = sg.PoseGatekeeper(None, cfg, fps=30.0)        # model_path=None -> no YOLO load
assert gk.model is None


def _lying_person(tid, cx=300.0, cy=200.0):
    """A wide, flat, fully-confident skeleton centered at (cx,cy): spine ~0deg
    (shoulders left of hips, same y) + wide short box -> horizontal under the
    side-on default cfg (flat spine aligned to image x-axis AND wide box)."""
    box = (cx - 90, cy - 25, cx + 90, cy + 25)     # wide, short -> aspect ~3.6
    kp = np.tile([cx, cy, 0.9], (17, 1)).astype(float)
    kp[sg.KP_LEFT_SHOULDER] = [cx - 60, cy, 0.9]
    kp[sg.KP_RIGHT_SHOULDER] = [cx - 60, cy, 0.9]
    kp[sg.KP_LEFT_HIP] = [cx + 60, cy, 0.9]
    kp[sg.KP_RIGHT_HIP] = [cx + 60, cy, 0.9]
    return (tid, box, kp)


# empty scene -> empty list, frame_count still advances
assert gk.ingest([]) == [] and gk.frame_count == 1
# one still horizontal person, driven long enough -> SLEEPING, carries the track id
probe = sg.SleepStateTracker(cfg, fps=30.0)
last = []
# need the stillness window to fill before the sleep streak can accrue
for _ in range(probe.frames_to_sleep + gk.stillness_window + 5):
    last = gk.ingest([_lying_person(42)])
assert len(last) == 1 and last[0].track_id == 42
assert last[0].horizontal is True and last[0].state == SL, (last[0].horizontal, last[0].state)
# two people in one frame stay independent and both surface
two = gk.ingest([_lying_person(42), _lying_person(7, cx=120.0, cy=120.0)])
assert {m.track_id for m in two} == {42, 7}
# evaluate() on a model-less gatekeeper must refuse, not crash obscurely
try:
    gk.evaluate(np.zeros((10, 10, 3)))
    raise AssertionError("evaluate() should require a model")
except RuntimeError:
    pass
print("ingest core OK")

print("\nALL LOGIC TESTS PASSED")
