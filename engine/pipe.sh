#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   pipe.sh /path/to/video.mp4
#
# Optional env overrides:
#   NAME=V2
#   OUTPUT_ROOT=@OVOW_OUTPUTS@
#   CUDA_VISIBLE_DEVICES=0
#   LABELS="car,table,..."   # skip Qwen label discovery
#   LOCK_STATIC=1            # 1=lock static poses, 0=keep per-frame poses
#   RENDER_BG=black          # black|rgb
#   FPS=10
#   EXPORT_BLENDER_GLB=1     # 1=export aligned animated GLB with plane
#   EXPORT_PHYSICS_GLB=1     # 1=export physics-projected GLB (Y-up, XY plane in Blender)
#   RUN_MOTION324=1          # 1=run Motion324 for deform objects
#   MOTION324_BACKEND=hunyuan
#   MOTION324_INPUT_ROOT=@OVOW_OUTPUTS@/motion324_inputs
#   MOTION324_OUTPUT_ROOT=@OVOW_OUTPUTS@/motion324_outputs
#   MOTION324_ROOT=@MOTION324_DIR@
#   MOTION324_PY=@MOTION_PY@
#   BLENDER_BIN=@BLENDER_BIN@
#   BLENDER_LIB=@BLENDER_LIB@
#   DEFORM_POSE_MODE=single_track
#   DEFORM_FRAME_STEP=1
#   DEFORM_MASK_STRIDE=3
#   DEFORM_RENDER_VIDEO=1
#   EXPORT_SCENE_MESH_FRAMES=1
#   PLANE_NUM=5              # number of candidate planes
#   PLANE_BOTTOM=0.03        # bottom percent for mesh-plane selection
#   PHYSICS_BOTTOM=0.10      # bottom percent for physics projection
#   PHYSICS_ITERS=2          # projection iterations per frame
#   PHYSICS_MAX_DROP=1.0     # max downward projection distance
#   PHYSICS_ALLOW_DOWN=1     # 1=allow downward settle
#   PHYSICS_CONTACT=1        # 1=enable object-object contact

VIDEO="${1:?Usage: $0 /path/to/video.mp4}"
NAME="${NAME:-$(basename "$VIDEO")}"
NAME="${NAME%.*}"
OUTPUT_ROOT="${OUTPUT_ROOT:-@OVOW_OUTPUTS@}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOCK_STATIC="${LOCK_STATIC:-1}"
RENDER_BG="${RENDER_BG:-black}"
FPS="${FPS:-10}"
EXPORT_BLENDER_GLB="${EXPORT_BLENDER_GLB:-1}"
EXPORT_PHYSICS_GLB="${EXPORT_PHYSICS_GLB:-1}"
RUN_MOTION324="${RUN_MOTION324:-1}"
MOTION324_BACKEND="${MOTION324_BACKEND:-hunyuan}"
MOTION324_INPUT_ROOT="${MOTION324_INPUT_ROOT:-@OVOW_OUTPUTS@/motion324_inputs}"
MOTION324_OUTPUT_ROOT="${MOTION324_OUTPUT_ROOT:-@OVOW_OUTPUTS@/motion324_outputs}"
MOTION324_ROOT="${MOTION324_ROOT:-@MOTION324_DIR@}"
MOTION324_PY="${MOTION324_PY:-@MOTION_PY@}"
BLENDER_BIN="${BLENDER_BIN:-@BLENDER_BIN@}"
BLENDER_LIB="${BLENDER_LIB:-@BLENDER_LIB@}"
DEFORM_POSE_MODE="${DEFORM_POSE_MODE:-single_track}"
DEFORM_FRAME_STEP="${DEFORM_FRAME_STEP:-1}"
DEFORM_RENDER_VIDEO="${DEFORM_RENDER_VIDEO:-1}"
EXPORT_SCENE_MESH_FRAMES="${EXPORT_SCENE_MESH_FRAMES:-1}"
PLANE_NUM="${PLANE_NUM:-5}"
PLANE_BOTTOM="${PLANE_BOTTOM:-0.03}"
PHYSICS_BOTTOM="${PHYSICS_BOTTOM:-0.10}"
PHYSICS_ITERS="${PHYSICS_ITERS:-2}"
PHYSICS_MAX_DROP="${PHYSICS_MAX_DROP:-1.0}"
PHYSICS_ALLOW_DOWN="${PHYSICS_ALLOW_DOWN:-1}"
PHYSICS_CONTACT="${PHYSICS_CONTACT:-1}"

QWEN_PY="${QWEN_PY:-@QWEN_PY@}"
SAM3_PY="${SAM3_PY:-@SAM3_PY@}"
OPG_PY="${OPG_PY:-@OPG_PY@}"

QWEN_SCRIPT="@MASKING_DIR@/qwen_sam3_video_masks.py"
QWEN_MODEL="${QWEN_MODEL:-@CKPTS@/public_ckpts/model/Qwen3-VL-32B-Instruct}"
SAM3_CKPT="${SAM3_CKPT:-@SAM3_DIR@/checkpoints/sam3/sam3.pt}"
BATCH_CONFIG="${BATCH_CONFIG:-@ENGINE_DIR@/config/batch_config_example_legacy.json}"

REPO="@ENGINE_DIR@"
CONFIG_JSON="$OUTPUT_ROOT/recon_ready/$NAME/pipeline_config.json"
ALIGN_JSON=""

echo "[1/4] Qwen labels"
if [[ -n "${LABELS:-}" ]]; then
  "$QWEN_PY" "$QWEN_SCRIPT" \
    --video-path "$VIDEO" \
    --mode labels \
    --output-root "$OUTPUT_ROOT" \
    --labels "$LABELS" \
    --batch-config "$BATCH_CONFIG"
else
  "$QWEN_PY" "$QWEN_SCRIPT" \
    --video-path "$VIDEO" \
    --mode labels \
    --output-root "$OUTPUT_ROOT" \
    --qwen-model "$QWEN_MODEL" \
    --keyframe-count 5 \
    --dynamic-source motion \
    --default-dynamic-category rigid \
    --batch-config "$BATCH_CONFIG"
fi

echo "[2/4] SAM3 masks"
"$SAM3_PY" "$QWEN_SCRIPT" \
  --video-path "$VIDEO" \
  --mode masks \
  --labels-json "$OUTPUT_ROOT/metadata/${NAME}_labels.json" \
  --output-root "$OUTPUT_ROOT" \
  --sam3-ckpt "$SAM3_CKPT" \
  --batch-config "$BATCH_CONFIG"

echo "[2.5/4] Motion324 deform (if any)"
DEFORM_MANIFEST=$(
  PATH="@OPG_BIN@:$PATH" \
  "$OPG_PY" @ENGINE_DIR@/tools/build_deform_videos.py \
    --summary "$OUTPUT_ROOT/metadata/${NAME}_mask_summary.json" \
    --output-root "$MOTION324_INPUT_ROOT" \
    --video-path "$VIDEO"
)
export DEFORM_MANIFEST
DEFORM_COUNT=$(
  "$OPG_PY" - <<'PY'
import json, os, sys
path = os.environ.get("DEFORM_MANIFEST", "")
if not path:
    print(0)
    sys.exit(0)
data = json.loads(open(path, "r").read())
objs = data.get("objects", [])
print(len(objs))
PY
)

if [[ "$DEFORM_COUNT" -gt 0 ]]; then
  if [[ "$RUN_MOTION324" == "1" ]]; then
    echo "[2.6/4] Run Motion324 for deform objects"
    OBJ_LIST=$(
      "$OPG_PY" - <<'PY'
import json, os
data = json.loads(open(os.environ["DEFORM_MANIFEST"], "r").read())
for obj in data.get("objects", []):
    print(obj["name"] + "|" + obj["video"])
PY
    )
    while IFS="|" read -r OBJ_NAME OBJ_VIDEO; do
      if [[ -z "$OBJ_NAME" ]]; then
        continue
      fi
      echo "  - Motion324: $OBJ_NAME"
      PATH="$(dirname "$MOTION324_PY"):$PATH" \
      bash "$MOTION324_ROOT/scripts/4D_from_video.sh" "$OBJ_VIDEO" --backend "$MOTION324_BACKEND"
    done <<< "$OBJ_LIST"
  fi

  echo "[2.7/4] Scan Motion324 outputs"
  "$OPG_PY" @ENGINE_DIR@/tools/scan_motion324_outputs.py \
    --input-root "$MOTION324_INPUT_ROOT" \
    --output-root "$MOTION324_OUTPUT_ROOT" \
    --video-name "$NAME" >/dev/null
fi

echo "[3/4] Reconstruction"
LOG="$OUTPUT_ROOT/${NAME}_recon.log"
cd "$REPO"
PATH="@OPG_BIN@:$PATH" \
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
OPG_SKIP_PREVIEW=1 \
CONFIG_JSON_RIGID="$OUTPUT_ROOT/recon_ready/$NAME/pipeline_config_rigid.json"
CONFIG_JSON_USE="$CONFIG_JSON"
if [[ "$DEFORM_COUNT" -gt 0 ]]; then
  "$OPG_PY" @ENGINE_DIR@/tools/filter_pipeline_config.py \
    --input "$CONFIG_JSON" \
    --output "$CONFIG_JSON_RIGID" \
    --exclude-category deform
  CONFIG_JSON_USE="$CONFIG_JSON_RIGID"
fi

"$OPG_PY" pipeline.py --config "$CONFIG_JSON_USE" | tee "$LOG"

RUN_ROOT="$(grep -m 1 'Done. Output:' "$LOG" | sed 's/.*Done. Output: //')"
if [[ -z "$RUN_ROOT" ]]; then
  RUN_ROOT="$(ls -1dt "$OUTPUT_ROOT"/video_pipeline_* | head -n 1)"
fi
RUN_DIR="$RUN_ROOT/$NAME"

if [[ ! -d "$RUN_DIR" ]]; then
  echo "ERROR: run dir not found: $RUN_DIR" >&2
  exit 1
fi

if [[ "$LOCK_STATIC" == "1" ]]; then
  echo "[3.5/4] Lock static poses"
  export RUN_DIR CONFIG_JSON
  PATH="@OPG_BIN@:$PATH" \
  "$OPG_PY" - <<'PY'
import json
from pathlib import Path
import cv2
import os

run_dir = Path(os.environ["RUN_DIR"])
config_path = Path(os.environ["CONFIG_JSON"])

with config_path.open("r", encoding="utf-8") as f:
    cfg = json.load(f)

static_names = {o["name"] for o in cfg.get("objects", []) if str(o.get("category", "")).lower() == "static"}
objects_root = run_dir / "objects"

for obj_dir in objects_root.iterdir():
    if not obj_dir.is_dir() or obj_dir.name not in static_names:
        continue
    pose_path = obj_dir / "pose_result" / "poses.json"
    if not pose_path.exists():
        continue
    poses = json.loads(pose_path.read_text())
    frame_ids = sorted(int(k) for k in poses.keys() if k.isdigit())
    if not frame_ids:
        continue
    mask_dir = obj_dir / "masks"
    best_frame = None
    best_area = -1
    if mask_dir.exists():
        for fid in frame_ids:
            mp = mask_dir / f"{fid:06d}.png"
            if not mp.exists():
                continue
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            area = int((m > 0).sum())
            if area > best_area:
                best_area, best_frame = area, fid
    if best_frame is None:
        best_frame = frame_ids[0]
    locked = {str(fid): poses[str(best_frame)] for fid in frame_ids}
    (pose_path.parent / "poses_locked.json").write_text(json.dumps(locked, indent=2))
PY
fi

if [[ "$EXPORT_BLENDER_GLB" == "1" || "$EXPORT_PHYSICS_GLB" == "1" ]]; then
  echo "[3.8/4] Fit plane alignment"
  ALIGN_JSON="$RUN_DIR/alignment_plane.json"
  PATH="@OPG_BIN@:$PATH" \
  "$OPG_PY" @ENGINE_DIR@/tools/fit_plane_align.py \
    --run-dir "$RUN_DIR" \
    --config "$CONFIG_JSON" \
    --pcd "$RUN_DIR/scene_point_cloud_frame_all.ply" \
    --static-only \
    --num-planes "$PLANE_NUM" \
    --bottom-percent "$PLANE_BOTTOM" \
    --out "$ALIGN_JSON"
fi

if [[ "$EXPORT_BLENDER_GLB" == "1" ]]; then
  echo "[3.9/4] Export aligned Blender GLB (with plane)"
  PATH="@OPG_BIN@:$PATH" \
  "$OPG_PY" @ENGINE_DIR@/tools/export_scene_glb_anim.py \
    --run-dir "$RUN_DIR" \
    --config "$CONFIG_JSON" \
    --output "$RUN_DIR/scene_anim_blender_aligned_plane_v3.glb" \
    --use-locked-static \
    --coord blender_noflip \
    --alignment "$ALIGN_JSON" \
    --add-plane \
    --plane-z static_minz
fi

if [[ "$EXPORT_PHYSICS_GLB" == "1" ]]; then
  echo "[3.10/4] Physics Z-projection (keep animation)"
  PHYS_LOCK_FLAG=""
  if [[ "$LOCK_STATIC" == "1" ]]; then
    PHYS_LOCK_FLAG="--use-locked-static"
  fi
  PHYS_ALLOW_FLAG=""
  if [[ "$PHYSICS_ALLOW_DOWN" == "1" ]]; then
    PHYS_ALLOW_FLAG="--allow-down"
  fi
  PHYS_CONTACT_FLAG=""
  if [[ "$PHYSICS_CONTACT" == "1" ]]; then
    PHYS_CONTACT_FLAG="--contact-objects"
  fi

  PATH="@OPG_BIN@:$PATH" \
  "$OPG_PY" @ENGINE_DIR@/tools/physics_project_z.py \
    --run-dir "$RUN_DIR" \
    --config "$CONFIG_JSON" \
    --alignment "$ALIGN_JSON" \
    --plane-z zero \
    --bottom-percent "$PHYSICS_BOTTOM" \
    --iters "$PHYSICS_ITERS" \
    --max-drop "$PHYSICS_MAX_DROP" \
    $PHYS_LOCK_FLAG \
    $PHYS_ALLOW_FLAG \
    $PHYS_CONTACT_FLAG

  echo "[3.11/4] Export physics GLB (Y-up, XY plane in Blender)"
  PATH="@OPG_BIN@:$PATH" \
  "$OPG_PY" @ENGINE_DIR@/tools/export_scene_glb_anim.py \
    --run-dir "$RUN_DIR" \
    --config "$CONFIG_JSON" \
    --output "$RUN_DIR/scene_anim_blender_physics_projected_contact_v3_yup.glb" \
    --use-locked-static \
    --pose-name poses_physics.json \
    --coord blender_noflip \
    --alignment "$ALIGN_JSON" \
    --add-plane \
    --plane-z zero
fi

if [[ "$DEFORM_COUNT" -gt 0 ]]; then
  MOTION324_MANIFEST="$MOTION324_OUTPUT_ROOT/$NAME/manifest.json"
  export MOTION324_MANIFEST
  if [[ -f "$MOTION324_MANIFEST" ]]; then
    OBJ_LINES=$(
      "$OPG_PY" - <<'PY'
import json, os
data = json.loads(open(os.environ["MOTION324_MANIFEST"], "r").read())
for obj in data.get("objects", []):
    print(obj["name"])
PY
    )

    DEFORM_MASK_STRIDE_RESOLVED="${DEFORM_MASK_STRIDE:-}"
    if [[ -z "$DEFORM_MASK_STRIDE_RESOLVED" ]]; then
      DEFORM_MASK_STRIDE_RESOLVED="$(
        "$OPG_PY" - "$BATCH_CONFIG" <<'PY'
import json
import pathlib
import sys
path = pathlib.Path(sys.argv[1])
try:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    stride = int(cfg.get("tracker", {}).get("sample_stride", 1) or 1)
except Exception:
    stride = 1
print(max(1, stride))
PY
      )"
    fi
    if [[ -z "$DEFORM_MASK_STRIDE_RESOLVED" ]]; then
      DEFORM_MASK_STRIDE_RESOLVED="1"
    fi
    echo "[3.12/4] Deform mask stride: $DEFORM_MASK_STRIDE_RESOLVED"
    DEFORM_RENDER_FLAG=""
    if [[ "$DEFORM_RENDER_VIDEO" == "1" ]]; then
      DEFORM_RENDER_FLAG="--render-video"
    fi

    if [[ "$DEFORM_POSE_MODE" != "ref" && ! -x "$BLENDER_BIN" ]]; then
      echo "ERROR: $DEFORM_POSE_MODE pose mode requires Blender binary: $BLENDER_BIN" >&2
      exit 1
    fi

    echo "[3.13/4] Deform scale + full-frame pose estimation"
    while IFS= read -r OBJ_NAME; do
      if [[ -z "$OBJ_NAME" ]]; then
        continue
      fi
      PYTHONPATH="$REPO/oneposeviagen/fpose:$PYTHONPATH" \
      "$OPG_PY" @ENGINE_DIR@/tools/deform_pose_pipeline.py \
        --run-dir "$RUN_DIR" \
        --mask-summary "$OUTPUT_ROOT/metadata/${NAME}_mask_summary.json" \
        --object-name "$OBJ_NAME" \
        --motion-output-root "$MOTION324_OUTPUT_ROOT" \
        --manifest "$MOTION324_MANIFEST" \
        --pose-mode "$DEFORM_POSE_MODE" \
        --frame-step "$DEFORM_FRAME_STEP" \
        --mask-stride "$DEFORM_MASK_STRIDE_RESOLVED" \
        $DEFORM_RENDER_FLAG \
        --blender-bin "$BLENDER_BIN" \
        --blender-lib "$BLENDER_LIB"
    done <<< "$OBJ_LINES"

    echo "[3.14/4] Build deform world mesh sequences"
    while IFS= read -r OBJ_NAME; do
      if [[ -z "$OBJ_NAME" ]]; then
        continue
      fi
      OBJ_ROOT="$MOTION324_OUTPUT_ROOT/$NAME/$OBJ_NAME"
      MESH_FRAMES="$OBJ_ROOT/mesh_frames"
      POSE_WORLD="$MOTION324_OUTPUT_ROOT/$NAME/$OBJ_NAME/poses_fp_world.json"
      SCALE_JSON="$MOTION324_OUTPUT_ROOT/$NAME/$OBJ_NAME/scale.json"
      WORLD_FRAMES="$OBJ_ROOT/world_mesh_frames"
      if [[ ! -d "$MESH_FRAMES" ]]; then
        echo "  [Skip] mesh frames not found: $MESH_FRAMES"
        continue
      fi
      if [[ ! -f "$POSE_WORLD" || ! -f "$SCALE_JSON" ]]; then
        echo "  [Skip] missing pose/scale for $OBJ_NAME"
        continue
      fi

      "$OPG_PY" @ENGINE_DIR@/tools/deform_apply_world_pose.py \
        --mesh-frames "$MESH_FRAMES" \
        --poses-world "$POSE_WORLD" \
        --scale 1.0 \
        --scale-json "$SCALE_JSON" \
        --output-dir "$WORLD_FRAMES"
    done <<< "$OBJ_LINES"

    DEFORM_WORLD_FRAMES_DIR="world_mesh_frames"
    if [[ "$EXPORT_PHYSICS_GLB" == "1" ]]; then
      if [[ ! -f "$ALIGN_JSON" ]]; then
        echo "  [Warn] alignment not found, skip deform physics projection: $ALIGN_JSON"
      else
        echo "[3.14/4] Physics Z-projection for deform mesh sequences"
        PHYS_LOCK_FLAG=""
        if [[ "$LOCK_STATIC" == "1" ]]; then
          PHYS_LOCK_FLAG="--use-locked-static"
        fi
        PHYS_ALLOW_FLAG=""
        if [[ "$PHYSICS_ALLOW_DOWN" == "1" ]]; then
          PHYS_ALLOW_FLAG="--allow-down"
        fi
        PHYS_CONTACT_FLAG=""
        if [[ "$PHYSICS_CONTACT" == "1" ]]; then
          PHYS_CONTACT_FLAG="--contact-objects"
        fi

        PATH="@OPG_BIN@:$PATH" \
        "$OPG_PY" @ENGINE_DIR@/tools/physics_project_z_deform_seq.py \
          --run-dir "$RUN_DIR" \
          --config "$CONFIG_JSON" \
          --alignment "$ALIGN_JSON" \
          --motion-output-root "$MOTION324_OUTPUT_ROOT" \
          --video-name "$NAME" \
          --manifest "$MOTION324_MANIFEST" \
          --deform-frames-dir world_mesh_frames \
          --deform-output-frames-dir world_mesh_frames_physics \
          --rigid-pose-name poses_physics.json \
          --plane-z zero \
          --bottom-percent "$PHYSICS_BOTTOM" \
          --iters "$PHYSICS_ITERS" \
          --max-drop "$PHYSICS_MAX_DROP" \
          $PHYS_LOCK_FLAG \
          $PHYS_ALLOW_FLAG \
          $PHYS_CONTACT_FLAG

        DEFORM_WORLD_FRAMES_DIR="world_mesh_frames_physics"
      fi
    fi

    if [[ "$EXPORT_SCENE_MESH_FRAMES" == "1" ]]; then
      echo "[3.15/4] Export unified scene mesh frames (static+rigid+deform)"
      SCENE_POSE_NAME=""
      if [[ "$EXPORT_PHYSICS_GLB" == "1" ]]; then
        SCENE_POSE_NAME="poses_physics.json"
      fi
      EXPORT_CMD=(
        "$OPG_PY" @ENGINE_DIR@/tools/export_scene_mesh_frames.py
        --run-dir "$RUN_DIR"
        --config "$CONFIG_JSON"
        --output-dir "$RUN_DIR/scene_mesh_frames_all_world"
        --deform-root "$MOTION324_OUTPUT_ROOT"
        --deform-manifest "$MOTION324_MANIFEST"
        --deform-frames-dir "$DEFORM_WORLD_FRAMES_DIR"
      )
      if [[ -n "$SCENE_POSE_NAME" ]]; then
        EXPORT_CMD+=(--pose-name "$SCENE_POSE_NAME")
      fi
      if [[ "$LOCK_STATIC" == "1" ]]; then
        EXPORT_CMD+=(--use-locked-static)
      fi
      if [[ -f "$ALIGN_JSON" ]]; then
        EXPORT_CMD+=(--alignment "$ALIGN_JSON")
      fi
      PATH="@OPG_BIN@:$PATH" "${EXPORT_CMD[@]}"
    fi
  fi
fi

echo "[4/4] Render mesh video"
POSE_NAME="poses.json"
LOCK_TAG="unlocked"
if [[ "$LOCK_STATIC" == "1" ]]; then
  POSE_NAME="poses_locked.json"
  LOCK_TAG="locked"
fi

OUT_DIR="$RUN_DIR/render_mesh_${RENDER_BG}_${LOCK_TAG}"
PATH="@OPG_BIN@:$PATH" \
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
"$OPG_PY" oneposeviagen/scripts/render_multi_objects.py \
  --objects_root "$RUN_DIR/objects" \
  --intrinsics "$RUN_DIR/intrinsics.json" \
  --rgb_dir "$RUN_DIR/rgb" \
  --out_dir "$OUT_DIR" \
  --background "$RENDER_BG" \
  --light \
  --pose_name "$POSE_NAME"

cd "$OUT_DIR"
PATH="@OPG_BIN@:$PATH" \
ffmpeg -y -framerate "$FPS" -i %06d.png -c:v libx264 -pix_fmt yuv420p "$RUN_DIR/render_mesh_${RENDER_BG}_${LOCK_TAG}.mp4"

echo "Done."
echo "Run dir: $RUN_DIR"
echo "Video:   $RUN_DIR/render_mesh_${RENDER_BG}_${LOCK_TAG}.mp4"
if [[ "$DEFORM_COUNT" -gt 0 && "$EXPORT_SCENE_MESH_FRAMES" == "1" ]]; then
  echo "Scene:   $RUN_DIR/scene_mesh_frames_all_world"
fi
