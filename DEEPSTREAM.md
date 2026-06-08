# DeepStream deployment

The production path for `sleep_gatekeeper.py` on NVIDIA hardware. The OpenCV +
Ultralytics loop is the dev/validation backend; **DeepStream is how this ships to
fixed RGB CCTV** — hardware NVDEC decode, batched TensorRT inference, and a
hardened multi-stream `nvtracker`, which is exactly what the RTSP (F9/C2) and
multi-person (F8) concerns need.

## What is and isn't shared

All sleep logic is **reused unchanged**. The backends differ only in how they get
detections into `PoseGatekeeper.ingest(detections)`:

| Concern | OpenCV backend (`sleep_gatekeeper.py`) | DeepStream backend (`sleep_deepstream.py`) |
|---|---|---|
| Decode | `cv2.VideoCapture` | NVDEC via `uridecodebin` |
| Detect + track | `model.track` (Ultralytics ByteTrack) | `nvinfer` (YOLO-pose TRT) + `nvtracker` (NvSORT) |
| Keypoints | `result.keypoints` | `obj_meta.mask_params.get_mask_array()` |
| Track id | `result.boxes.id` | `obj_meta.object_id` |
| **Sleep logic** | `PoseGatekeeper.ingest` | **same `PoseGatekeeper.ingest`** |

`ingest((track_id, box, keypoints)…)` is the single seam. Because the logic lives
below it, `_test_logic.py` (the `ingest core OK` group builds a model-less
`PoseGatekeeper` and feeds synthetic detections) covers **both** deployments.

## Pipeline

```
uridecodebin*N -> nvstreammux -> nvinfer(YOLO-pose) -> nvtracker(NvSORT)
              -> [probe: ingest()] -> nvvideoconvert -> nvdsosd -> sink
```

The buffer probe sits on the **nvtracker src pad** (ids assigned by then), reads
each `NvDsObjectMeta` per frame per `source_id`, un-pads the keypoints to source
pixels, and drives one `PoseGatekeeper` per stream. State transitions print as
`[stream S][track T] -> STATE`; optional per-stream JSONL via `--log-dir`.

## Prerequisites (Linux x86 dGPU or Jetson — NOT Windows)

1. **DeepStream SDK 7.x/8.x** installed (provides `nvinfer`, `nvtracker`, the
   `NvMultiObjectTracker` lib, and `pyds` + `gi` Python bindings).
2. **YOLO-pose TensorRT engine + custom output parser.** Easiest:
   [marcoslucianops/DeepStream-Yolo-Pose](https://github.com/marcoslucianops/DeepStream-Yolo-Pose):
   - Export `yolo11s-pose.pt` (or v8/NAS) → ONNX with its `export_*.py`.
   - `make -C nvdsinfer_custom_impl_Yolo_pose` to build the parser `.so`.
   - That parser attaches the 17 COCO keypoints to `mask_params` — the format
     `extract_keypoints()` expects. Keep `maintain-aspect-ratio=1` +
     `symmetric-padding=1` (the letterbox un-pad assumes symmetric padding).

## Configure

- `deepstream/config_infer_primary_yolo_pose.txt` — fill the two `===FILL===`
  paths (engine + custom parser `.so`). `NET_W/NET_H` in `sleep_deepstream.py`
  must match this config's network input (default 640×640).
- `deepstream/config_tracker_NvSORT.yml` — NvSORT (no ReID engine, no RGBA
  buffers; light on edge). Swap to `config_tracker_NvDCF_accuracy.yml` (ships with
  the SDK) or NvDeepSORT for crowded/occluded scenes. The low-level `.so` is found
  via `$NVDS_TRACKER_LIB`, else the SDK default path.

## Coordinate-space note (read before tuning motion)

Both the bbox (`rect_params`) and the keypoints are resolved into the **muxer frame
space** (`MUX_W × MUX_H`, default 1280×720). `nvstreammux` resizes every source to
that; `extract_keypoints` un-pads the network-space keypoints back to mux space via
`_letterbox_gain_pad(MUX_W, MUX_H)`. So the motion metric (kp displacement ÷ bbox
diagonal) is self-consistent and `motion_thresh`/`micro_motion_thresh` transfer from
the OpenCV tuning. Two rules:
- **Set `MUX_W/MUX_H` to your camera's aspect ratio** (16:9 default). The old
  `nvstreammux` stretches to these dims; a wrong aspect distorts the posture
  geometry (spine angle, box ratio).
- **Mixed-resolution cameras** → use the new streammux (`USE_NEW_NVSTREAMMUX=yes`),
  which passes native frames; then capture per-source caps into `src_dims` in the
  `pad-added` handler and un-pad per source.

## H200 tuning (this is the deploy target)

- **gpu-id** on every GPU element (`--gpu-id N` to pin a GPU on a multi-GPU node).
- **dGPU memory**: surfaces use `NVBUF_MEM_CUDA_UNIFIED` (=3). On Jetson change to 0.
- **RTSP**: `nvurisrcbin` (not `uridecodebin`) → built-in reconnect
  (`rtsp-reconnect-interval/attempts`), TCP transport, NVDEC decode. This is the
  C2/F9 robustness, handled by the SDK instead of the OpenCV hand-rolled loop.
- **Batch**: `--batch-size` (default = stream count). H200 HBM3e + SM headroom
  takes large batches; keep ≥ number of streams. nvinfer `batch-size` is overridden
  to match.
- **FP8**: Hopper supports FP8 (~2× FP16). Build the engine with `--fp8` (trtexec or
  DeepStream-Yolo export); keep `network-mode=2` (engine precision wins). Validate
  accuracy on CCTV footage before switching off FP16.
- **Headless**: default sink is `fakesink` (no display on a server). `--display`
  only on a workstation with EGL. For remote viewing, add an encode→RTSP sink branch.
- **queues** between stages let decode/infer/track/post pipeline across CPU+GPU
  instead of lockstep — the throughput lever for many streams.
- **Many streams**: NVDEC is the usual ceiling; the H200's multiple decoders fan out
  dozens of 1080p H.264/H.265 feeds. Watch `nvidia-smi dmon` (dec %, sm %).

## Run

```bash
python3 sleep_deepstream.py file:///abs/clip.mp4 --log-dir outputs        # headless
python3 sleep_deepstream.py rtsp://cam1 rtsp://cam2 ... --gpu-id 0        # multi-stream
python3 sleep_deepstream.py rtsp://cam --ref-angle 130                    # angled CCTV (F3/F4)
python3 sleep_deepstream.py file:///abs/clip.mp4 --display                # workstation only
```

## Status

Written against the documented DeepStream 7/8 + `pyds` APIs and the
marcoslucianops keypoint layout, but **not yet run on a GPU box** (no DeepStream
on the dev machine). Validate end-to-end on target hardware before relying on it:
confirm keypoint coords land in source space, ids are stable across frames, and
the per-stream gatekeepers reach SLEEPING on a known clip. `ingest()` itself is
unit-covered and identical to the validated OpenCV path.
