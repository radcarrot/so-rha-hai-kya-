#!/usr/bin/env python3
"""
DeepStream backend for the sleep-state detector (Linux x86 dGPU / Jetson).

Target: NVIDIA H200 (Hopper dGPU, 141GB HBM3e, FP8, many NVDEC engines) — a
headless server fanning many RTSP CCTV streams. Tuned accordingly: nvurisrcbin
RTSP reconnect, per-element gpu-id, dGPU unified surface memory, queues for
multi-stream pipelining, headless fakesink default, large muxer/nvinfer batch,
FP8-ready engine (see deepstream/config_infer_primary_yolo_pose.txt).

This is the **production deployment path** for `sleep_gatekeeper.py`. It swaps the
OpenCV + Ultralytics capture loop for an NVIDIA DeepStream GStreamer pipeline:

    source(s) -> nvstreammux -> nvinfer (YOLO-pose, TensorRT)
              -> nvtracker (NvMultiObjectTracker) -> nvvideoconvert
              -> nvdsosd -> sink

The crucial point: **all sleep logic is reused unchanged.** A buffer probe on the
nvtracker src pad reads each person's track id + bbox (NvDsObjectMeta) and pose
keypoints (mask_params), assembles the same `(track_id, box, keypoints)` tuples the
OpenCV path produces, and calls `PoseGatekeeper.ingest(detections)`. Geometry,
One-Euro smoothing, per-track stillness, hysteresis and occlusion handling all live
in `sleep_gatekeeper.py` and are covered by `_test_logic.py` for BOTH backends.

  WHY DeepStream for this project: the deployment target is fixed RGB CCTV, often
  many RTSP streams. DeepStream gives hardware NVDEC decode, batched TensorRT
  inference, and a hardened multi-stream nvtracker — exactly the C2/F9 (RTSP) and
  F8 (multi-person) concerns, solved by the SDK instead of by hand.

--------------------------------------------------------------------------------
NOT runnable on Windows / without a GPU. Requires (Linux x86 dGPU or Jetson):
  - NVIDIA DeepStream SDK 7.x/8.x  (provides Gst-nvinfer, Gst-nvtracker, the
    NvMultiObjectTracker low-level lib, and the `pyds` Python bindings)
  - A TensorRT engine for a YOLO-pose model + the matching custom output-parser
    library. The straightforward route is marcoslucianops/DeepStream-Yolo-Pose,
    which builds `nvdsinfer_custom_impl_Yolo_pose` and attaches the 17 COCO
    keypoints to each object's `mask_params` (the format this probe reads).

Setup (on the deploy box), summarized — see DEEPSTREAM.md:
  1. Export your YOLO-pose .pt to ONNX, build a TensorRT engine.
  2. Build the custom parser lib; point `deepstream/config_infer_primary_yolo_pose.txt`
     at the engine + lib.
  3. python3 sleep_deepstream.py file:///abs/clip.mp4
     python3 sleep_deepstream.py rtsp://cam1 rtsp://cam2   # multi-stream
--------------------------------------------------------------------------------
"""
from __future__ import annotations

import argparse
import math
import sys
from ctypes import c_float, sizeof
from pathlib import Path

# Shared, backend-agnostic sleep logic (no Ultralytics/torch needed here).
from sleep_gatekeeper import (
    HeuristicConfig,
    PoseGatekeeper,
    SleepStateTracker,
    JsonlLogger,
    FrameMetrics,
    frame_record,
    OUTPUT_DIR,
)

import gi  # noqa: E402  (GStreamer is only present on the deploy box)
gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib  # noqa: E402
import pyds  # noqa: E402  (DeepStream Python bindings)

# COCO-17 pose: nvinfer custom parser packs keypoints as 17 * (x, y, conf) floats.
NUM_KEYPOINTS = 17

HERE = Path(__file__).resolve().parent
CONFIG_INFER = str(HERE / "deepstream" / "config_infer_primary_yolo_pose.txt")
CONFIG_TRACKER = str(HERE / "deepstream" / "config_tracker_NvSORT.yml")

# Network input dims (must match the nvinfer config / engine) for letterbox un-pad.
NET_W, NET_H = 640, 640
# Muxer output dims = the frame size nvinfer and nvtracker actually see. BOTH the
# bbox (rect_params) and the un-padded keypoints live in THIS space, so geometry +
# normalized motion are self-consistent here regardless of source resolution.
# Set to your camera resolution / aspect (16:9 default) to avoid stretch distortion
# of the posture geometry. For mixed-resolution cameras, use the new streammux
# (USE_NEW_NVSTREAMMUX=yes), which passes native frames and disables this resize.
MUX_W, MUX_H = 1280, 720

# dGPU (H200) surface memory. NVBUF_MEM_CUDA_UNIFIED=3 works across mux/convert on
# x86 dGPU; on Jetson this must be 0/4 instead. H200 is dGPU -> 3.
NVBUF_MEM_CUDA_UNIFIED = 3


# --------------------------------------------------------------------------- #
# Letterbox un-pad: map keypoints from network-input space (NET_W x NET_H) back to
# the MUXER frame space (MUX_W x MUX_H), which is exactly where rect_params (bbox)
# live. nvinfer letterboxes the mux frame into the net with maintain-aspect-ratio=1
# + symmetric-padding=1, so un-padding with img = mux dims lands keypoints in mux
# space alongside the bbox -> the kp-displacement / bbox-diagonal motion metric is
# self-consistent. (With the new streammux, pass per-source native dims instead.)
# --------------------------------------------------------------------------- #
def _letterbox_gain_pad(img_w: int, img_h: int) -> tuple:
    gain = min(NET_W / img_w, NET_H / img_h)
    pad_x = (NET_W - img_w * gain) / 2.0
    pad_y = (NET_H - img_h * gain) / 2.0
    return gain, pad_x, pad_y


def extract_keypoints(obj_meta, gain: float, pad_x: float, pad_y: float):
    """Read the 17x3 pose keypoints the custom YOLO-pose parser attached to this
    object's `mask_params`, un-padded to source-image pixels. Returns a flat list
    of [x, y, conf] rows (length 17). If no mask data is present (detector without
    the pose parser), returns zeros so `ingest` treats the torso as occluded."""
    mp = obj_meta.mask_params
    if mp is None or mp.size < NUM_KEYPOINTS * 3 * sizeof(c_float):
        return [[0.0, 0.0, 0.0] for _ in range(NUM_KEYPOINTS)]
    data = mp.get_mask_array()                     # numpy float32 view, len >= 51
    kpts = []
    for i in range(NUM_KEYPOINTS):
        x = (float(data[i * 3 + 0]) - pad_x) / gain
        y = (float(data[i * 3 + 1]) - pad_y) / gain
        c = float(data[i * 3 + 2])
        kpts.append([x, y, c])
    return kpts


# --------------------------------------------------------------------------- #
# Per-source state: one PoseGatekeeper (model-less) per stream, so multi-camera
# tracks/state never bridge. Keyed by frame_meta.source_id.
# --------------------------------------------------------------------------- #
class StreamWorkers:
    def __init__(self, cfg: HeuristicConfig, fps: float, src_dims: dict,
                 logger_dir: Path | None):
        self.cfg = cfg
        self.fps = fps
        self.src_dims = src_dims                    # source_id -> (w, h)
        self.logger_dir = logger_dir
        self._gk: dict = {}
        self._log: dict = {}

    def gatekeeper(self, source_id: int) -> PoseGatekeeper:
        gk = self._gk.get(source_id)
        if gk is None:
            # model_path=None: detections come from nvinfer/nvtracker, not YOLO here.
            gk = PoseGatekeeper(None, self.cfg, self.fps)
            self._gk[source_id] = gk
        return gk

    def logger(self, source_id: int):
        if self.logger_dir is None:
            return None
        lg = self._log.get(source_id)
        if lg is None:
            self.logger_dir.mkdir(parents=True, exist_ok=True)
            lg = JsonlLogger(str(self.logger_dir / f"stream{source_id}.jsonl"))
            self._log[source_id] = lg
        return lg

    def close(self):
        for lg in self._log.values():
            lg.close()
            print(f"[log] wrote {lg.count} records -> {lg.path}")


def tracker_src_pad_probe(pad, info, workers: StreamWorkers):
    """nvtracker src-pad probe: per frame, per source, build detections from object
    meta (+ keypoints) and drive the shared sleep logic via `ingest`."""
    buf = info.get_buffer()
    if buf is None:
        return Gst.PadProbeReturn.OK
    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buf))
    l_frame = batch_meta.frame_meta_list
    while l_frame is not None:
        frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        sid = frame_meta.source_id
        img_w, img_h = workers.src_dims.get(sid, (MUX_W, MUX_H))
        gain, pad_x, pad_y = _letterbox_gain_pad(img_w, img_h)

        detections = []
        l_obj = frame_meta.obj_meta_list
        while l_obj is not None:
            obj = pyds.NvDsObjectMeta.cast(l_obj.data)
            r = obj.rect_params
            box = (r.left, r.top, r.left + r.width, r.top + r.height)
            kpts = extract_keypoints(obj, gain, pad_x, pad_y)
            detections.append((obj.object_id, box, kpts))   # object_id = nvtracker id
            l_obj = l_obj.next

        gk = workers.gatekeeper(sid)
        persons = gk.ingest(detections)
        fi = gk.frame_count

        for m in persons:
            if m.changed:
                print(f"[stream {sid}][track {m.track_id}] -> {m.state} (frame {fi})")

        lg = workers.logger(sid)
        if lg is not None:
            if persons:
                for m in persons:
                    lg.write(frame_record(m, workers.fps, fi))
            else:
                empty = FrameMetrics(detected=False, state=SleepStateTracker.PASSIVE,
                                     reason="no person detected")
                lg.write(frame_record(empty, workers.fps, fi))

        l_frame = l_frame.next
    return Gst.PadProbeReturn.OK


# --------------------------------------------------------------------------- #
# Pipeline construction
# --------------------------------------------------------------------------- #
def _make(factory: str, name: str):
    el = Gst.ElementFactory.make(factory, name)
    if el is None:
        sys.stderr.write(f"Unable to create element: {factory}\n")
        sys.exit(1)
    return el


def _is_live(uri: str) -> bool:
    return uri.startswith(("rtsp://", "rtspt://"))


def build_pipeline(uris: list, cfg: HeuristicConfig, fps: float,
                   logger_dir: Path | None, display: bool,
                   gpu_id: int = 0, batch_size: int = 0):
    Gst.init(None)
    pipeline = Gst.Pipeline()
    n = len(uris)
    batch_size = batch_size or n            # default: one batch slot per stream
    live = any(_is_live(u) for u in uris)

    streammux = _make("nvstreammux", "stream-muxer")
    streammux.set_property("batch-size", batch_size)
    streammux.set_property("width", MUX_W)
    streammux.set_property("height", MUX_H)
    streammux.set_property("batched-push-timeout", 1000000 // int(max(1, fps)))  # ~1 frame
    streammux.set_property("live-source", 1 if live else 0)
    streammux.set_property("gpu-id", gpu_id)
    streammux.set_property("nvbuf-memory-type", NVBUF_MEM_CUDA_UNIFIED)  # dGPU (H200)
    pipeline.add(streammux)

    # Per-source bins. nvurisrcbin handles RTSP reconnect + NVDEC decode on the H200
    # (the C2/F9 concern, solved by the SDK); it also decodes files. All frames are
    # resized to MUX_W x MUX_H at the muxer, so src_dims is the mux size for every
    # source (un-pad reference space). For mixed-resolution cameras switch to the new
    # streammux and capture per-source caps here instead.
    src_dims = {}
    for i, uri in enumerate(uris):
        bin_ = _make("nvurisrcbin", f"src-{i}")
        bin_.set_property("uri", uri)
        bin_.set_property("gpu-id", gpu_id)
        if live:
            bin_.set_property("rtsp-reconnect-interval", 10)   # secs; 0 = off
            bin_.set_property("rtsp-reconnect-attempts", -1)   # retry forever
            bin_.set_property("latency", 200)
            bin_.set_property("select-rtp-protocol", 4)        # TCP (robust over WAN)
        pipeline.add(bin_)
        src_dims[i] = (MUX_W, MUX_H)

        def _on_pad(_bin, pad, idx=i):
            if not (pad.get_current_caps() or pad.query_caps(None)).to_string().startswith("video/"):
                return
            sinkpad = streammux.request_pad_simple(f"sink_{idx}")
            if pad.link(sinkpad) != Gst.PadLinkReturn.OK:
                sys.stderr.write(f"Failed to link source {idx} to muxer\n")
        bin_.connect("pad-added", _on_pad)

    pgie = _make("nvinfer", "primary-inference")
    pgie.set_property("config-file-path", CONFIG_INFER)
    pgie.set_property("batch-size", batch_size)
    pgie.set_property("gpu-id", gpu_id)

    tracker = _make("nvtracker", "tracker")
    _load_tracker_config(tracker, CONFIG_TRACKER, gpu_id)

    conv = _make("nvvideoconvert", "converter")
    conv.set_property("gpu-id", gpu_id)
    conv.set_property("nvbuf-memory-type", NVBUF_MEM_CUDA_UNIFIED)
    osd = _make("nvdsosd", "onscreendisplay")
    # H200 is a headless server -> fakesink by default. --display only for a
    # workstation with EGL; for remote viewing add an RTSP/encode sink branch.
    if display:
        sink = _make("nveglglessink", "display-sink")
    else:
        sink = _make("fakesink", "fakesink")
        sink.set_property("enable-last-sample", 0)
    sink.set_property("sync", 0)               # don't throttle to wall clock

    # Queues decouple stages so decode/infer/track/post pipeline across CPU+GPU
    # instead of running lockstep -> needed for many-stream throughput.
    q1, q2, q3 = (_make("queue", f"q{i}") for i in range(1, 4))
    for el in (pgie, tracker, conv, osd, sink, q1, q2, q3):
        pipeline.add(el)

    streammux.link(q1); q1.link(pgie)
    pgie.link(q2); q2.link(tracker)
    tracker.link(q3); q3.link(conv)
    conv.link(osd); osd.link(sink)

    workers = StreamWorkers(cfg, fps, src_dims, logger_dir)
    tracker_src = tracker.get_static_pad("src")
    tracker_src.add_probe(Gst.PadProbeType.BUFFER, tracker_src_pad_probe, workers)
    return pipeline, workers


def _load_tracker_config(tracker, yml_path: str, gpu_id: int = 0):
    """Point nvtracker at the NvMultiObjectTracker low-level lib + its YAML config.
    The .so ships with the DeepStream SDK; the path differs by version, so resolve
    the env var the SDK sets, then fall back to the documented default location."""
    import os
    lib = os.environ.get(
        "NVDS_TRACKER_LIB",
        "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so")
    tracker.set_property("ll-lib-file", lib)
    tracker.set_property("ll-config-file", yml_path)
    tracker.set_property("tracker-width", 960)     # /32; bigger -> better small-CCTV recall
    tracker.set_property("tracker-height", 544)
    tracker.set_property("gpu-id", gpu_id)
    tracker.set_property("compute-hw", 1)          # 1 = GPU


def run(uris: list, cfg: HeuristicConfig, fps: float, logger_dir: Path | None,
        display: bool, gpu_id: int = 0, batch_size: int = 0) -> int:
    pipeline, workers = build_pipeline(uris, cfg, fps, logger_dir, display,
                                       gpu_id, batch_size)
    loop = GLib.MainLoop()

    def _bus(_bus, msg):
        t = msg.type
        if t == Gst.MessageType.EOS:
            print("End of stream.")
            loop.quit()
        elif t == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            sys.stderr.write(f"[error] {err}: {dbg}\n")
            loop.quit()
        return True

    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", _bus)

    print(f"DeepStream detector running on {len(uris)} stream(s) @ assumed {fps:.1f} fps. "
          f"Ctrl-C to quit.")
    pipeline.set_state(Gst.State.PLAYING)
    try:
        loop.run()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        pipeline.set_state(Gst.State.NULL)
        workers.close()
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DeepStream sleep-state detector (Linux x86 dGPU / Jetson)")
    p.add_argument("uris", nargs="+",
                   help="One or more URIs: file:///abs/path.mp4 or rtsp://host/...")
    p.add_argument("--fps", type=float, default=30.0,
                   help="Stream FPS for the seconds->frames window conversions "
                        "(DeepStream batches at the muxer rate; default 30).")
    p.add_argument("--ref-angle", type=float, default=None, metavar="DEG",
                   help="Reference lie axis for angled CCTV (F3/F4); implies no wide-box gate.")
    p.add_argument("--gpu-id", type=int, default=0,
                   help="CUDA device for all GPU elements (default 0; pick a GPU on a "
                        "multi-GPU H200 node).")
    p.add_argument("--batch-size", type=int, default=0,
                   help="Muxer/nvinfer batch (default 0 = one slot per stream). On H200 "
                        "this can be large; keep >= number of streams.")
    p.add_argument("--display", action="store_true",
                   help="Use the EGL display sink (workstation only). Default headless "
                        "fakesink for an H200 server.")
    p.add_argument("--log-dir", default=None, metavar="DIR",
                   help=f"Write per-stream JSONL here (default: no logging; "
                        f"bare runs can use {OUTPUT_DIR}).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = HeuristicConfig()
    if args.ref_angle is not None:
        cfg.reference_angle_deg = args.ref_angle
        cfg.require_wide_box = False                # angled view -> box isn't wide
    log_dir = Path(args.log_dir) if args.log_dir else None
    return run(args.uris, cfg, args.fps, log_dir, args.display,
               args.gpu_id, args.batch_size)


if __name__ == "__main__":
    sys.exit(main())
