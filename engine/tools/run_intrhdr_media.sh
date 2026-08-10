#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="@OVOW_ROOT@/IntrinsicHDR"
PYTHON_BIN="@HDR_PY@"
GPU_ID="${CUDA_VISIBLE_DEVICES:-1}"
KEEP_TEMP="0"

IMAGE_PATH=""
VIDEO_PATH=""
OUTPUT_PATH=""

usage() {
  cat <<'USAGE'
Usage:
  bash run_intrhdr_media.sh (--image /path/to/input.png | --video /path/to/input.mp4) [options]

Options:
  --image PATH         Input image path
  --video PATH         Input video path; only the first frame is used
  --output PATH        Output EXR path (default: same dir/same basename .exr)
  --gpu ID             GPU id for inference (default: current CUDA_VISIBLE_DEVICES, else 1)
  --project-dir DIR    IntrinsicHDR project dir
  --python PATH        Python path in hdr env
  --keep-temp 0|1      Keep temporary dirs (default: 0)
  -h, --help           Show this help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image)
      IMAGE_PATH="$2"
      shift 2
      ;;
    --video)
      VIDEO_PATH="$2"
      shift 2
      ;;
    --output)
      OUTPUT_PATH="$2"
      shift 2
      ;;
    --gpu)
      GPU_ID="$2"
      shift 2
      ;;
    --project-dir)
      PROJECT_DIR="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --keep-temp)
      KEEP_TEMP="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown arg: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -n "$IMAGE_PATH" && -n "$VIDEO_PATH" ]]; then
  echo "ERROR: pass only one of --image or --video." >&2
  exit 1
fi
if [[ -z "$IMAGE_PATH" && -z "$VIDEO_PATH" ]]; then
  echo "ERROR: one of --image or --video is required." >&2
  usage
  exit 1
fi
if [[ -n "$IMAGE_PATH" && ! -f "$IMAGE_PATH" ]]; then
  echo "ERROR: image not found: $IMAGE_PATH" >&2
  exit 1
fi
if [[ -n "$VIDEO_PATH" && ! -f "$VIDEO_PATH" ]]; then
  echo "ERROR: video not found: $VIDEO_PATH" >&2
  exit 1
fi
if [[ ! -f "$PROJECT_DIR/inference.py" ]]; then
  echo "ERROR: inference.py not found under project dir: $PROJECT_DIR" >&2
  exit 1
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: python binary not executable: $PYTHON_BIN" >&2
  exit 1
fi
if [[ "$KEEP_TEMP" != "0" && "$KEEP_TEMP" != "1" ]]; then
  echo "ERROR: --keep-temp must be 0 or 1 (got: $KEEP_TEMP)" >&2
  exit 1
fi

SOURCE_PATH="$IMAGE_PATH"
SOURCE_KIND="image"
if [[ -n "$VIDEO_PATH" ]]; then
  SOURCE_PATH="$VIDEO_PATH"
  SOURCE_KIND="video"
fi

if [[ -z "$OUTPUT_PATH" ]]; then
  src_dir="$(dirname "$SOURCE_PATH")"
  src_name="$(basename "$SOURCE_PATH")"
  src_stem="${src_name%.*}"
  OUTPUT_PATH="$src_dir/$src_stem.exr"
fi

mkdir -p "$(dirname "$OUTPUT_PATH")"

run_tag="$(date +%Y%m%d_%H%M%S)"
src_stem="$(basename "${SOURCE_PATH%.*}")"
tmp_root="$(dirname "$OUTPUT_PATH")/.intrhdr_tmp_${src_stem}_${run_tag}"
input_dir="$tmp_root/input_exr"
infer_out_dir="$tmp_root/inference_out"
mkdir -p "$input_dir" "$infer_out_dir"

cleanup() {
  if [[ "$KEEP_TEMP" == "0" && -d "$tmp_root" ]]; then
    rm -rf "$tmp_root"
  fi
}
trap cleanup EXIT

export OPENCV_IO_ENABLE_OPENEXR=1
export SOURCE_KIND
export SOURCE_PATH
export INPUT_DIR="$input_dir"

"$PYTHON_BIN" - <<'PY'
import os
import cv2
import numpy as np

source_kind = os.environ["SOURCE_KIND"]
source_path = os.environ["SOURCE_PATH"]
input_dir = os.environ["INPUT_DIR"]
exr_path = os.path.join(input_dir, "frame000.exr")

if source_kind == "video":
    cap = cv2.VideoCapture(source_path)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read first frame from {source_path}")
else:
    frame = cv2.imread(source_path, cv2.IMREAD_UNCHANGED)
    if frame is None:
        raise RuntimeError(f"Failed to read image: {source_path}")
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] >= 4:
        frame = frame[:, :, :3]
    elif frame.ndim != 3 or frame.shape[2] != 3:
        raise RuntimeError(f"Unsupported image shape for {source_path}: {frame.shape}")

if np.issubdtype(frame.dtype, np.integer):
    max_val = float(np.iinfo(frame.dtype).max)
    frame_f = frame.astype(np.float32) / max(1.0, max_val)
else:
    frame_f = frame.astype(np.float32)
    frame_max = float(np.nanmax(frame_f)) if frame_f.size else 0.0
    if frame_max > 1.0:
        frame_f = frame_f / max(255.0, frame_max)

frame_f = np.clip(frame_f, 0.0, None)
if not cv2.imwrite(exr_path, frame_f, [cv2.IMWRITE_EXR_COMPRESSION, 1]):
    raise RuntimeError(f"Failed to write EXR: {exr_path}")

print(exr_path)
PY

export CUDA_VISIBLE_DEVICES="$GPU_ID"
"$PYTHON_BIN" "$PROJECT_DIR/inference.py" \
  --test_imgs "$input_dir" \
  --output_path "$infer_out_dir" \
  --use_exr

src_exr="$infer_out_dir/predictions/frame000.exr"
if [[ ! -f "$src_exr" ]]; then
  echo "ERROR: inference output missing: $src_exr" >&2
  exit 1
fi

cp -f "$src_exr" "$OUTPUT_PATH"
echo "[OK] Output EXR: $OUTPUT_PATH"
if [[ "$KEEP_TEMP" == "1" ]]; then
  echo "[OK] Temp dir kept: $tmp_root"
fi
