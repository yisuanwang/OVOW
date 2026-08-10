#!/usr/bin/env bash
set -euo pipefail

# One-click helper:
# 1) run scene pipeline step 18 on a chosen GPU
# 2) paste masked RGB (chair_01, chair_04, chair_05 by default) onto camview render

PIPELINE="@ENGINE_DIR@/run_steps_scene_pipeline.sh"
PYTHON_BIN="${PYTHON_BIN:-@OPG_PY@}"
GPU_ID="${GPU_ID:-2}"

VIDEO="@OVOW_ROOT@/data_bench/batch_data/indoor3/indoor3.mp4"
RUN_DIR="@OVOW_OUTPUTS@/ws/indoor3_20260305_180324_ff21d54adefb/video_pipeline_20260305_183313/indoor3"
WS_ROOT="@OVOW_OUTPUTS@/ws/indoor3_20260305_180324_ff21d54adefb"
SCENE="indoor3"
CHAIRS="${CHAIRS:-chair_01,chair_04,chair_05}"
SKIP_STEP18=0
MASK_BRIGHTNESS="${MASK_BRIGHTNESS:-0.88}"
MASK_SATURATION="${MASK_SATURATION:-0.90}"
MASK_ALPHA="${MASK_ALPHA:-0.92}"

usage() {
  cat <<'USAGE'
Usage:
  bash tools/run_indoor3_step18_maskrgb.sh [options]

Options:
  --gpu-id N            CUDA_VISIBLE_DEVICES value (default: 2)
  --video PATH          Input video path
  --run-dir PATH        Pipeline run dir (must end with .../indoor3)
  --workspace-root PATH Workspace root containing masks/<scene>/
  --scene NAME          Scene name under masks/ (default: indoor3)
  --chairs CSV          Objects to paste, comma-separated (default: chair_01,chair_04,chair_05)
  --python PATH         Python executable (default: @OPG_PY@)
  --skip-step18 0|1     1: skip step18 and only do mask-RGB paste
  --mask-brightness F   Masked RGB brightness factor (default: 0.88)
  --mask-saturation F   Masked RGB saturation factor (default: 0.90)
  --mask-alpha F        Blend factor with render (1=full replace, default: 0.92)
  -h, --help            Show this help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu-id)
      GPU_ID="$2"; shift 2 ;;
    --video)
      VIDEO="$2"; shift 2 ;;
    --run-dir)
      RUN_DIR="$2"; shift 2 ;;
    --workspace-root)
      WS_ROOT="$2"; shift 2 ;;
    --scene)
      SCENE="$2"; shift 2 ;;
    --chairs)
      CHAIRS="$2"; shift 2 ;;
    --python)
      PYTHON_BIN="$2"; shift 2 ;;
    --skip-step18)
      SKIP_STEP18="$2"; shift 2 ;;
    --mask-brightness)
      MASK_BRIGHTNESS="$2"; shift 2 ;;
    --mask-saturation)
      MASK_SATURATION="$2"; shift 2 ;;
    --mask-alpha)
      MASK_ALPHA="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1 ;;
  esac
done

if [[ ! -f "$PIPELINE" ]]; then
  echo "Pipeline script not found: $PIPELINE" >&2
  exit 1
fi
if [[ ! -d "$RUN_DIR" ]]; then
  echo "Run dir not found: $RUN_DIR" >&2
  exit 1
fi
if [[ ! -d "$WS_ROOT/masks/$SCENE" ]]; then
  echo "Mask root not found: $WS_ROOT/masks/$SCENE" >&2
  exit 1
fi

if [[ "$SKIP_STEP18" != "1" ]]; then
  echo "[1/2] Running step18 on GPU $GPU_ID"
  CUDA_VISIBLE_DEVICES="$GPU_ID" bash "$PIPELINE" \
    --video "$VIDEO" \
    --run-dir "$RUN_DIR" \
    --step18-unlit-texture 1 18
else
  echo "[1/2] Skip step18 (SKIP_STEP18=1)"
fi

echo "[2/2] Pasting masked RGB onto camview render"
OUT_MP4="$RUN_DIR/fullscene_deform_objseq_textured_camview_maskrgb_${SCENE}.mp4"
OUT_TMP="${RUN_DIR}/.tmp_maskrgb_${SCENE}_fmp4.mp4"
export RUN_DIR WS_ROOT SCENE CHAIRS OUT_MP4 OUT_TMP MASK_BRIGHTNESS MASK_SATURATION MASK_ALPHA

"$PYTHON_BIN" - <<'PY'
import os
import cv2
import glob
import numpy as np

run_dir = os.environ["RUN_DIR"]
ws_root = os.environ["WS_ROOT"]
scene = os.environ["SCENE"]
chairs = [x.strip() for x in os.environ["CHAIRS"].split(",") if x.strip()]
out_mp4 = os.environ["OUT_MP4"]
out_tmp = os.environ["OUT_TMP"]
mask_brightness = float(os.environ.get("MASK_BRIGHTNESS", "1.0"))
mask_saturation = float(os.environ.get("MASK_SATURATION", "1.0"))
mask_alpha = float(os.environ.get("MASK_ALPHA", "1.0"))
mask_alpha = max(0.0, min(1.0, mask_alpha))

render_in = os.path.join(run_dir, "fullscene_deform_objseq_textured_camview.mp4")
if not os.path.isfile(render_in):
    raise FileNotFoundError(f"step18 output missing: {render_in}")

rgb_paths = sorted(glob.glob(os.path.join(run_dir, "rgb", "*.jpg")) + glob.glob(os.path.join(run_dir, "rgb", "*.png")))
if not rgb_paths:
    raise FileNotFoundError(f"no RGB frames in {os.path.join(run_dir, 'rgb')}")

mask_lists = {}
for obj in chairs:
    m = sorted(glob.glob(os.path.join(ws_root, "masks", scene, obj, "frame_*.png")))
    if not m:
        print(f"[Warn] no masks for {obj}, skip")
        continue
    mask_lists[obj] = m

if not mask_lists:
    raise RuntimeError("no valid mask object found")

cap = cv2.VideoCapture(render_in)
if not cap.isOpened():
    raise RuntimeError(f"failed to open video: {render_in}")

fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
n_out = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

if n_out <= 0:
    n_out = len(rgb_paths)

writer = cv2.VideoWriter(out_tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
if not writer.isOpened():
    raise RuntimeError(f"failed to open writer: {out_tmp}")

def map_idx(i: int, src_len: int, tgt_len: int) -> int:
    if src_len <= 1 or tgt_len <= 1:
        return 0
    return min(src_len - 1, int(i * src_len / tgt_len))

def tune_masked_rgb(src_bgr: np.ndarray) -> np.ndarray:
    if abs(mask_brightness - 1.0) < 1e-6 and abs(mask_saturation - 1.0) < 1e-6:
        return src_bgr
    hsv = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * mask_saturation, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * mask_brightness, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break

    ridx = map_idx(i, len(rgb_paths), n_out)
    src = cv2.imread(rgb_paths[ridx], cv2.IMREAD_COLOR)
    if src is None:
        raise RuntimeError(f"failed to read rgb frame: {rgb_paths[ridx]}")
    if src.shape[:2] != (h, w):
        src = cv2.resize(src, (w, h), interpolation=cv2.INTER_LINEAR)
    src_tuned = tune_masked_rgb(src)

    out = frame.copy()
    for obj, mlist in mask_lists.items():
        midx = map_idx(i, len(mlist), n_out)
        mask = cv2.imread(mlist[midx], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        m = mask > 127
        if mask_alpha >= 0.999:
            out[m] = src_tuned[m]
        else:
            blended = (mask_alpha * src_tuned[m].astype(np.float32) + (1.0 - mask_alpha) * out[m].astype(np.float32))
            out[m] = blended.astype(np.uint8)

    writer.write(out)
    i += 1

cap.release()
writer.release()
print(f"[OK] wrote temp video {out_tmp} (frames={i}, chairs={','.join(mask_lists.keys())})")
print(f"[Info] mask tuning: brightness={mask_brightness}, saturation={mask_saturation}, alpha={mask_alpha}")
PY

ffmpeg_bin="$("$PYTHON_BIN" - <<'PY'
import shutil
try:
    import imageio_ffmpeg  # type: ignore
except Exception:
    imageio_ffmpeg = None
ff = shutil.which("ffmpeg")
if not ff and imageio_ffmpeg is not None:
    try:
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ff = None
print(ff or "")
PY
)"

if [[ -n "$ffmpeg_bin" && -x "$ffmpeg_bin" ]]; then
  echo "[3/3] Transcoding to H.264 (yuv420p)"
  "$ffmpeg_bin" -y \
    -i "$OUT_TMP" \
    -c:v libx264 -preset medium -crf 18 \
    -pix_fmt yuv420p \
    -movflags +faststart \
    "$OUT_MP4"
  rm -f "$OUT_TMP"
  echo "[OK] H.264 output: $OUT_MP4"
else
  echo "[Warn] ffmpeg not found; keeping fallback codec output: $OUT_TMP"
  mv -f "$OUT_TMP" "$OUT_MP4"
fi

echo "[Done] $OUT_MP4"
