#!/bin/sh
# POSIX-compatible launcher: allow `sh run_steps_scene_pipeline.sh ...`.
if [ -z "${BASH_VERSION:-}" ]; then
  exec /usr/bin/env bash "$0" "$@"
fi
set -euo pipefail

# Step runner for full scene pipeline.
# Supports running selected steps, e.g.:
#   bash run_steps_scene_pipeline.sh --video /path/to/v3.mp4 1 2 3
#   bash run_steps_scene_pipeline.sh --video /path/to/v3.mp4 --name v3 6

VIDEO=""
NAME=""
RUN_DIR=""
OUT="@OVOW_OUTPUTS@"
OUT_BASE=""
WORKSPACE_ROOT=""
WORKSPACE_NEW="0"
WORKSPACE_NEW_EXPLICIT="0"
WORKSPACE_KEY=""
WORKSPACE_POINTER_FILE=""
REPO="@ENGINE_DIR@"
VIDEO_ROOT="@DATA_VIDEO@"
# Turnkey default used when the script is invoked with only step numbers,
# e.g. `sh run_steps_scene_pipeline.sh 1 2 3 4` after unpacking a handoff.
DEFAULT_VIDEO="@DATA_VIDEO@/default/default.mp4"
VIDEO_EXPLICIT="0"

QWEN_PY="@OPG_PY@"
SAM3_PY="@SAM3_PY@"
OPG_PY="@OPG_PY@"
MOTION_PY="@MOTION_PY@"

QWEN_SCRIPT="@MASKING_DIR@/qwen_sam3_video_masks.py"
BATCH_CONFIG="@ENGINE_DIR@/config/batch_config_example_legacy.json"
RECON_BACKBONE="legacy"
QWEN_BACKEND="api"
QWEN_BACKEND_EXPLICIT="0"
QWEN_API_MODEL="qwen3.5-plus"
QWEN_API_MODEL_LIST="qwen3.5-flash-2026-02-23,qwen3.5-plus-2026-02-15,qwen3.5-flash,qwen3.5-122b-a10b,qwen3.5-35b-a3b"
QWEN_API_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL=""
QWEN_API_KEY_ENV="DASHSCOPE_API_KEY"
QWEN_API_KEY=""

# Qwen label/category control (simple)
QWEN_LABEL_CATEGORY_ENABLE="1"     # 0=force legacy rules, 1=enable selected mode
QWEN_LABEL_CATEGORY_MODE="single"  # legacy|single|dual
QWEN_LABEL_CATEGORY_STRICT="1"
QWEN_LABEL_CATEGORY_MODEL=""
# Deprecated advanced knobs (kept for backward compatibility)
QWEN_CATEGORY_PASS="0"
QWEN_CATEGORY_PASS_STRICT="1"
QWEN_CATEGORY_API_MODEL=""
QWEN_MAX_NEW_TOKENS="2048"
QWEN_CATEGORY_MAX_NEW_TOKENS="2048"
SAM_MIN_OBJ_AREA="200"
PRUNE_LABELS=""
ADD_LABELS=""
ADD_LABEL_CATEGORY="static"
ADD_LABEL_OVERWRITE_CATEGORY="0"
MERGE_MASK_LABELS=""
MERGE_MASK_CATEGORY=""
MERGE_MASK_OUTPUT_LABEL=""

MOTION324_ROOT="@MOTION324_DIR@"
MOTION324_CKPT_ROOT="@CKPTS@"
HY3DGEN_MODELS_DEFAULT="@CKPTS@/hy3dgen"
BLENDER_BIN="@BLENDER_BIN@"
# 允许裸命令名(如默认 blender):归一成绝对路径,后续 [[ -x ]] 判据才可靠
BLENDER_BIN="$(command -v "$BLENDER_BIN" 2>/dev/null || echo "$BLENDER_BIN")"
BLENDER_LIB="@BLENDER_LIB@"
HDR_PY="@HDR_PY@"
INTRHDR_REPO="@OVOW_ROOT@/IntrinsicHDR"
INTRHDR_RUNNER="@ENGINE_DIR@/tools/run_intrhdr_media.sh"
MOTION324_BACKEND="hunyuan"
PLANE_NUM="5"
PLANE_BOTTOM="0.03"
GRAVITY_SIGN_MODE="object_region"
GRAVITY_SIGN_SAMPLES="5"
PHYSICS_ENABLE="0"
PHYSICS_BOTTOM="0.10"
PHYSICS_ITERS="2"
PHYSICS_MAX_DROP="1.0"
PHYSICS_ALLOW_DOWN="1"
PHYSICS_CONTACT="1"
LOCK_STATIC="1"
LOCK_STATIC_MODE="full"
LOCK_STATIC_EXPLICIT="0"
LOCK_STATIC_MODE_EXPLICIT="0"

DEFORM_FORCE_POSES="0"
DEFORM_FORCE_SCALE="0"
DEFORM_RENDER_VIDEO="1"   #0 可以节省pipe时间
DEFORM_EXPORT_VIDEO_FRAMES="0"
DEFORM_LOCK_POSE="0"                 #deform如果是原地形变可开
DEFORM_LOCK_FRAME="-1"               #-1=auto(最大mask帧)
DEFORM_LOCK_MESH="0"                 #1=冻结world_mesh_frames到锚帧

# deform 后端:motion324(step4 跑 Motion324 + blender)。可由环境变量 DEFORM_BACKEND 覆盖。
DEFORM_BACKEND="${DEFORM_BACKEND:-motion324}"

MOTION_NORMALIZE_ZOOM="1"
MOTION_NORMALIZE_TARGET_RATIO="0.65"
MOTION_NORMALIZE_SMOOTH="7"
MOTION_NORMALIZE_OUT_SIZE="512"
STEP18_UNLIT_TEXTURE="1"
STEP18_DEFORM_FRAMES_DIR="world_mesh_frames_physics"
STEP18_DEFORM_FRAMES_DIR_EXPLICIT="0"
STEP18_HDR=""
RERUN_OBJECTS=""
RERUN_ONLY_FAILED="1"
RERUN_ANCHOR_FRAME="-1"  # -1 = use batch config scale.anchor_frame
RERUN_REF_MAP=""
RERUN_REF_IMAGE=""
RERUN_SINGLE_OBJECT=""
RERUN_USE_FLUX_REF="0"

FLUX_PY="@FLUX_PY@"
FLUX2_REPO="@OVOW_ROOT@/flux2"
FLUX_STEP19_SCRIPT="@ENGINE_DIR@/tools/flux2_single_ref_edit.py"
FLUX_MODE="amodal"
FLUX_OBJ_NAME=""
FLUX_SEED="1234"
FLUX_OUT_WIDTH="518"
FLUX_OUT_HEIGHT="518"
FLUX_MATCH_IMAGE_SIZE="none"
FLUX_USE_RGB_CROP_REF="0"
FLUX_GPU=""
FLUX_PROMPT_AMODAL=""
FLUX_PROMPT_VIEW=""

STEPS=()
CONTINUE_ON_ERROR="1"

usage() {
  cat <<USAGE
Usage:
  bash run_steps_scene_pipeline.sh [options] <step> [step ...]

Options:
  --video PATH         Input video path (overrides auto path from --name)
  --video-root DIR     Video root for auto path from --name (default: ${VIDEO_ROOT})
  --name NAME          Scene name, e.g. v9 -> scene9/v9.mp4 under --video-root
  --out DIR            Output root (default: ${OUT})
  --workspace-root DIR Force workspace root (overrides auto workspace under --out)
  --new-workspace 0|1  Force create new workspace for this name/video (auto: step-1=>new, otherwise reuse latest)
  --run-dir DIR        Override run dir for steps >= 7
  --backend NAME       Motion324 backend (default: ${MOTION324_BACKEND})
  --deform-backend NAME  Deform backend: motion324 (default: ${DEFORM_BACKEND})
  --recon-backbone NAME  Static/rigid 3D backend for step 6: config|legacy|trellis2|pixal3d (default: ${RECON_BACKBONE})
  --batch-config PATH  Batch config JSON for step 6/tracker settings (default: ${BATCH_CONFIG})
  --qwen-backend NAME  Qwen labels backend: api|local (default: ${QWEN_BACKEND})
  --qwen-api-model M   Qwen API model for step 1 (default: ${QWEN_API_MODEL})
  --qwen-api-model-list L  Qwen API fallback model list for step 1 (default: ${QWEN_API_MODEL_LIST})
  --qwen-api-base-url U Qwen API base URL (default: ${QWEN_API_BASE_URL})
  --qwen-api-key-env V Env var name for Qwen API key (default: ${QWEN_API_KEY_ENV})
  --qwen-label-category-enable 0|1 Master switch for Qwen label category mode (default: ${QWEN_LABEL_CATEGORY_ENABLE})
  --qwen-label-category-mode MODE  Category mode: legacy|single|dual (default: ${QWEN_LABEL_CATEGORY_MODE})
  --qwen-label-category-strict 0|1  Strict category validation for selected mode (default: ${QWEN_LABEL_CATEGORY_STRICT})
  --qwen-label-category-model M  API model for selected category mode (default: --qwen-api-model)
  --qwen-max-new-tokens N  Max tokens for Qwen step-1 label/category call (default: ${QWEN_MAX_NEW_TOKENS})
  --qwen-category-pass 0|1  [Deprecated] old dual-pass switch (default: ${QWEN_CATEGORY_PASS})
  --qwen-category-pass-strict 0|1  [Deprecated] strict for old dual-pass switch (default: ${QWEN_CATEGORY_PASS_STRICT})
  --qwen-category-api-model M  [Deprecated] old dual-pass model override (default: --qwen-api-model)
  --qwen-category-max-new-tokens N  [Deprecated] max tokens for old dual-pass call (default: ${QWEN_CATEGORY_MAX_NEW_TOKENS})
  --sam-min-obj-area N  Minimum SAM3 mask area to keep instance (default: ${SAM_MIN_OBJ_AREA})
  --add-labels L        Step 1.4 labels to append to *_labels.json before SAM3 masks (comma-separated)
  --add-label-category C  Category for --add-labels: static|rigid|deform (default: ${ADD_LABEL_CATEGORY})
  --add-label-overwrite-category 0|1  Overwrite category for existing labels in step 1.4 (default: ${ADD_LABEL_OVERWRITE_CATEGORY})
  --prune-labels L      Step 1.5 labels to remove from *_labels.json (comma-separated)
  --merge-mask-labels A,B  Step 2.5 merge all masks from exactly two labels into one object
  --merge-mask-category C  Step 2.5 merged object category: static|rigid|deform
  --merge-mask-output-label L  Step 2.5 merged label name (default: "<A> with <B>")
  --plane-num N  Number of candidate planes for alignment fitting (default: ${PLANE_NUM})
  --plane-bottom X  Bottom-percent used to score plane candidates against object meshes (default: ${PLANE_BOTTOM})
  --gravity-sign-mode MODE  Plane-normal sign mode: camera_up|object_region|auto|none (default: ${GRAVITY_SIGN_MODE})
  --gravity-sign-samples N  Frames sampled for object-region gravity sign voting (default: ${GRAVITY_SIGN_SAMPLES})
  --physics-enable 0|1  Master switch for rigid/deform physics and physics-aware step 18 render (default: ${PHYSICS_ENABLE})
  --physics-bottom X  Bottom vertex fraction used by physics contact projection (default: ${PHYSICS_BOTTOM})
  --physics-iters N  Contact projection iterations per frame (default: ${PHYSICS_ITERS})
  --physics-max-drop X  Max downward settle distance in physics projection (default: ${PHYSICS_MAX_DROP})
  --physics-allow-down 0|1  Allow objects to move downward during physics settle (default: ${PHYSICS_ALLOW_DOWN})
  --physics-contact 0|1  Enable object-object contact during physics settle (default: ${PHYSICS_CONTACT})
  --continue-on-error 0|1  Continue running remaining steps after a step fails (default: ${CONTINUE_ON_ERROR})
  --rerun-objects OBJ1,OBJ2  Object names to rerun in step 16 (default: empty=auto)
  --rerun-only-failed 0|1  In step 16 rerun failed objects from report when --rerun-objects is empty (default: ${RERUN_ONLY_FAILED})
  --rerun-anchor-frame N  In step 16 override anchor frame for re-generation/scale (default: ${RERUN_ANCHOR_FRAME}; -1=use batch config)
  --rerun-ref-map PATH  In step 16 provide external ref images for object mesh generation
  --ref-image PATH     Step 16 shortcut for single object external image (requires --rerun-objects OBJ)
  --flux              Step 16: use latest image from RUN_DIR/objects/fluxoutput/<obj>/... as ref image (supports one or more --rerun-objects)
  --qwen-model PATH    Local Qwen model path/HF ID (auto-switches step 1 to local unless --qwen-backend is set)
  --lock-static 0|1    [Compat] static lock switch: 1->full, 0->off (default: ${LOCK_STATIC})
  --lock-static-mode MODE  Static lock mode: full|rot_only|off (default: ${LOCK_STATIC_MODE})
  --deform-force-poses 0|1  Recompute deform poses in step 8 (default: ${DEFORM_FORCE_POSES})
  --deform-force-scale 0|1  Recompute deform scale in step 8 (default: ${DEFORM_FORCE_SCALE})
  --deform-render-video 0|1 Render deform pose video in step 8 (default: ${DEFORM_RENDER_VIDEO})
  --deform-export-video-frames 0|1  Export deform pose preview frames to pose_result/normal_video_frames in step 8 (default: ${DEFORM_EXPORT_VIDEO_FRAMES})
  --deform-lock 0|1         Lock deform object world/camera poses after step 8 pose solve (default: ${DEFORM_LOCK_POSE})
  --deform-lock-frame N     Lock deform to frame N in step 8 (default: ${DEFORM_LOCK_FRAME}; -1=auto max-mask frame)
  --deform-lock-mesh 0|1    Freeze deform world mesh sequence to lock frame in step 8 (default: ${DEFORM_LOCK_MESH})
  --motion-normalize-zoom true|false|1|0  Enable zoom-normalized masked videos in step 3 (default: ${MOTION_NORMALIZE_ZOOM})
  --motion-normalize-target-ratio R  Target object ratio in step 3 normalize mode (default: ${MOTION_NORMALIZE_TARGET_RATIO})
  --motion-normalize-smooth N  Temporal smoothing window in step 3 normalize mode (default: ${MOTION_NORMALIZE_SMOOTH})
  --motion-normalize-out-size N  Output side size in step 3 normalize mode (default: ${MOTION_NORMALIZE_OUT_SIZE})
  --step18-unlit-texture 0|1  Render step 18 with unlit emission material (disable PBR shading, default: ${STEP18_UNLIT_TEXTURE})
  --step18-deform-frames-dir DIR  Step 18 deform frame source dir (world_mesh_frames|world_mesh_frames_physics, default: ${STEP18_DEFORM_FRAMES_DIR})
  --hdr PATH|auto  Step 18 HDR EXR/HDR world lighting (use auto for RUN_DIR/lighting/scene_intrinsic_hdr.exr)
  --flux-obj-name OBJS   Object name(s) under RUN_DIR/objects for step 19 (single or comma-separated)
  --flux-mode MODE       Step 19 mode: amodal|view (default: ${FLUX_MODE})
  --flux-seed N          Step 19 seed for FLUX generation (default: ${FLUX_SEED})
  --flux-width N         Step 19 output width (default: ${FLUX_OUT_WIDTH})
  --flux-height N        Step 19 output height (default: ${FLUX_OUT_HEIGHT})
  --flux-match-image-size V  Step 19 match image size index (e.g. 0) or none (default: ${FLUX_MATCH_IMAGE_SIZE})
  --flux-use-rgb-crop-ref 0|1  Step 19 pass both masked crop and original RGB crop as references (default: ${FLUX_USE_RGB_CROP_REF})
  --flux-gpu ID          Optional CUDA_VISIBLE_DEVICES override for step 19
  --flux-prompt-amodal T Optional custom prompt for step 19 amodal mode
  --flux-prompt-view T   Optional custom prompt for step 19 view mode
  --help               Show this help

Steps:
  1   Qwen labels
  1.4 Add labels JSON before SAM3 masks
  1.5 Prune labels JSON before SAM3 masks
  2   SAM3 masks
  2.5 Merge two label masks into one object label
  3   Build Motion324 deform inputs
  4   Run Motion324 for deform objects
  5   Scan Motion324 outputs
  6   Run pipeline for static+rigid (exclude deform)
  7   Fit plane + rigid/static physics
  8   Deform scale+pose + build deform world mesh sequence
  9   Deform physics sync (frame mesh)
  10  Export unified scene mesh frames (static+rigid+deform)
  11  Export static+rigid GLB (respects static lock mode)
  12  Export static+rigid physics GLB
  13  Export full-scene GLB pre-physics (rigid/static + deform animation, no-plane, UV-seam-safe)
  14  Export full-scene GLB physics (rigid/static + deform animation, UV-seam-safe)
  15  Generate intrinsic HDR EXR from the input video first frame
  16  Rerun failed step-6 objects and refresh scene point clouds
  17  Render full-scene + deform white-model video (left white model / right RGB)
  18  Render full-scene + deform textured video (left textured / right RGB)
  19  FLUX.2 single-reference edit for one object (amodal or view)
  20  Render mixed video (left white model / right textured)
  21  Split a video into frame images (PNG)

Example:
  bash run_steps_scene_pipeline.sh --video @DATA_VIDEO@/scene3/v3.mp4 1 2 3
  bash run_steps_scene_pipeline.sh --name demo1 --add-labels book --add-label-category rigid 1.4 2
  bash run_steps_scene_pipeline.sh --name demo1 --prune-labels sandbox 1.5 2
  bash run_steps_scene_pipeline.sh --name demo1 --merge-mask-labels robot,watering_can --merge-mask-category deform --merge-mask-output-label "robot with watering_can" 2.5 3 4
  bash run_steps_scene_pipeline.sh --name v9 1 2 3
  CUDA_VISIBLE_DEVICES=0 bash run_steps_scene_pipeline.sh --name v9 --recon-backbone pixal3d 6
  CUDA_VISIBLE_DEVICES=1 bash @ENGINE_DIR@/run_steps_scene_pipeline.sh --name v15 --run-dir @OVOW_OUTPUTS@/video_pipeline_20260222_185124/v15 16
  bash run_steps_scene_pipeline.sh --video @OVOW_OUTPUTS@/video_pipeline_20260227_211917/indoor2/indoor2.mp4 --run-dir @OVOW_OUTPUTS@/video_pipeline_20260227_211917/indoor2 --rerun-objects nightstand_01 --flux 16
  CUDA_VISIBLE_DEVICES=2 bash @ENGINE_DIR@/run_steps_scene_pipeline.sh --video @DATA_VIDEO@/scene25/indoor2.mp4 --run-dir @OVOW_OUTPUTS@/video_pipeline_20260227_211917/indoor2 --flux-obj-name pillow_01 --flux-mode amodal 19
  bash run_steps_scene_pipeline.sh --video /path/to/any_video.mp4 21
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --video)
      VIDEO="$2"
      VIDEO_EXPLICIT="1"
      shift 2
      ;;
    --video-root)
      VIDEO_ROOT="$2"
      shift 2
      ;;
    --name)
      NAME="$2"
      shift 2
      ;;
    --out)
      OUT="$2"
      shift 2
      ;;
    --workspace-root)
      WORKSPACE_ROOT="$2"
      shift 2
      ;;
    --new-workspace)
      WORKSPACE_NEW="$2"
      WORKSPACE_NEW_EXPLICIT="1"
      shift 2
      ;;
    --run-dir)
      RUN_DIR="$2"
      shift 2
      ;;
    --backend)
      MOTION324_BACKEND="$2"
      shift 2
      ;;
    --deform-backend)
      DEFORM_BACKEND="$2"
      shift 2
      ;;
    --recon-backbone)
      RECON_BACKBONE="$2"
      shift 2
      ;;
    --batch-config)
      BATCH_CONFIG="$2"
      shift 2
      ;;
    --qwen-backend)
      QWEN_BACKEND="$2"
      QWEN_BACKEND_EXPLICIT="1"
      shift 2
      ;;
    --qwen-api-model)
      QWEN_API_MODEL="$2"
      shift 2
      ;;
    --qwen-api-model-list)
      QWEN_API_MODEL_LIST="$2"
      shift 2
      ;;
    --qwen-api-base-url)
      QWEN_API_BASE_URL="$2"
      shift 2
      ;;
    --qwen-api-key-env)
      QWEN_API_KEY_ENV="$2"
      shift 2
      ;;
    --qwen-label-category-enable)
      QWEN_LABEL_CATEGORY_ENABLE="$2"
      shift 2
      ;;
    --qwen-label-category-mode)
      QWEN_LABEL_CATEGORY_MODE="$2"
      shift 2
      ;;
    --qwen-label-category-strict)
      QWEN_LABEL_CATEGORY_STRICT="$2"
      shift 2
      ;;
    --qwen-label-category-model)
      QWEN_LABEL_CATEGORY_MODEL="$2"
      shift 2
      ;;
    --qwen-max-new-tokens)
      QWEN_MAX_NEW_TOKENS="$2"
      shift 2
      ;;
    --qwen-category-pass)
      QWEN_CATEGORY_PASS="$2"
      shift 2
      ;;
    --qwen-category-pass-strict)
      QWEN_CATEGORY_PASS_STRICT="$2"
      shift 2
      ;;
    --qwen-category-api-model)
      QWEN_CATEGORY_API_MODEL="$2"
      shift 2
      ;;
    --qwen-category-max-new-tokens)
      QWEN_CATEGORY_MAX_NEW_TOKENS="$2"
      shift 2
      ;;
    --sam-min-obj-area)
      SAM_MIN_OBJ_AREA="$2"
      shift 2
      ;;
    --add-labels)
      ADD_LABELS="$2"
      shift 2
      ;;
    --add-label-category)
      ADD_LABEL_CATEGORY="$2"
      shift 2
      ;;
    --add-label-overwrite-category)
      ADD_LABEL_OVERWRITE_CATEGORY="$2"
      shift 2
      ;;
    --prune-labels)
      PRUNE_LABELS="$2"
      shift 2
      ;;
    --merge-mask-labels)
      MERGE_MASK_LABELS="$2"
      shift 2
      ;;
    --merge-mask-category)
      MERGE_MASK_CATEGORY="$2"
      shift 2
      ;;
    --merge-mask-output-label)
      MERGE_MASK_OUTPUT_LABEL="$2"
      shift 2
      ;;
    --plane-num)
      PLANE_NUM="$2"
      shift 2
      ;;
    --plane-bottom)
      PLANE_BOTTOM="$2"
      shift 2
      ;;
    --gravity-sign-mode)
      GRAVITY_SIGN_MODE="$2"
      shift 2
      ;;
    --gravity-sign-samples)
      GRAVITY_SIGN_SAMPLES="$2"
      shift 2
      ;;
    --physics-enable)
      PHYSICS_ENABLE="$2"
      shift 2
      ;;
    --physics-bottom)
      PHYSICS_BOTTOM="$2"
      shift 2
      ;;
    --physics-iters)
      PHYSICS_ITERS="$2"
      shift 2
      ;;
    --physics-max-drop)
      PHYSICS_MAX_DROP="$2"
      shift 2
      ;;
    --physics-allow-down)
      PHYSICS_ALLOW_DOWN="$2"
      shift 2
      ;;
    --physics-contact)
      PHYSICS_CONTACT="$2"
      shift 2
      ;;
    --continue-on-error)
      CONTINUE_ON_ERROR="$2"
      shift 2
      ;;
    --rerun-objects)
      RERUN_OBJECTS="$2"
      shift 2
      ;;
    --rerun-only-failed)
      RERUN_ONLY_FAILED="$2"
      shift 2
      ;;
    --rerun-anchor-frame)
      RERUN_ANCHOR_FRAME="$2"
      shift 2
      ;;
    --rerun-ref-map)
      RERUN_REF_MAP="$2"
      shift 2
      ;;
    --ref-image|--ref_image)
      RERUN_REF_IMAGE="$2"
      shift 2
      ;;
    --flux)
      RERUN_USE_FLUX_REF="1"
      shift
      ;;
    --qwen-model)
      QWEN_MODEL="$2"
      shift 2
      ;;
    --lock-static)
      LOCK_STATIC="$2"
      LOCK_STATIC_EXPLICIT="1"
      shift 2
      ;;
    --lock-static-mode)
      LOCK_STATIC_MODE="$2"
      LOCK_STATIC_MODE_EXPLICIT="1"
      shift 2
      ;;
    --deform-force-poses)
      DEFORM_FORCE_POSES="$2"
      shift 2
      ;;
    --deform-force-scale)
      DEFORM_FORCE_SCALE="$2"
      shift 2
      ;;
    --deform-render-video)
      DEFORM_RENDER_VIDEO="$2"
      shift 2
      ;;
    --deform-export-video-frames)
      DEFORM_EXPORT_VIDEO_FRAMES="$2"
      shift 2
      ;;
    --deform-lock)
      DEFORM_LOCK_POSE="$2"
      shift 2
      ;;
    --deform-lock-frame)
      DEFORM_LOCK_FRAME="$2"
      shift 2
      ;;
    --deform-lock-mesh)
      DEFORM_LOCK_MESH="$2"
      shift 2
      ;;
    --motion-normalize-zoom)
      MOTION_NORMALIZE_ZOOM="$2"
      shift 2
      ;;
    --motion-normalize-target-ratio)
      MOTION_NORMALIZE_TARGET_RATIO="$2"
      shift 2
      ;;
    --motion-normalize-smooth)
      MOTION_NORMALIZE_SMOOTH="$2"
      shift 2
      ;;
    --motion-normalize-out-size)
      MOTION_NORMALIZE_OUT_SIZE="$2"
      shift 2
      ;;
    --step18-unlit-texture)
      STEP18_UNLIT_TEXTURE="$2"
      shift 2
      ;;
    --step18-deform-frames-dir)
      STEP18_DEFORM_FRAMES_DIR="$2"
      STEP18_DEFORM_FRAMES_DIR_EXPLICIT="1"
      shift 2
      ;;
    --hdr)
      STEP18_HDR="$2"
      shift 2
      ;;
    --flux-obj-name)
      FLUX_OBJ_NAME="$2"
      shift 2
      ;;
    --flux-mode)
      FLUX_MODE="$2"
      shift 2
      ;;
    --flux-seed)
      FLUX_SEED="$2"
      shift 2
      ;;
    --flux-width)
      FLUX_OUT_WIDTH="$2"
      shift 2
      ;;
    --flux-height)
      FLUX_OUT_HEIGHT="$2"
      shift 2
      ;;
    --flux-match-image-size)
      FLUX_MATCH_IMAGE_SIZE="$2"
      shift 2
      ;;
    --flux-use-rgb-crop-ref)
      FLUX_USE_RGB_CROP_REF="$2"
      shift 2
      ;;
    --flux-gpu)
      FLUX_GPU="$2"
      shift 2
      ;;
    --flux-prompt-amodal)
      FLUX_PROMPT_AMODAL="$2"
      shift 2
      ;;
    --flux-prompt-view)
      FLUX_PROMPT_VIEW="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      STEPS+=("$1")
      shift
      ;;
  esac
done

if [[ "$QWEN_BACKEND_EXPLICIT" != "1" && -n "$QWEN_MODEL" ]]; then
  QWEN_BACKEND="local"
fi

if [[ "$QWEN_BACKEND" != "api" && "$QWEN_BACKEND" != "local" ]]; then
  echo "ERROR: --qwen-backend must be api or local (got: $QWEN_BACKEND)" >&2
  exit 1
fi

if [[ "$QWEN_BACKEND" == "api" ]]; then
  if [[ -n "$QWEN_API_KEY" ]]; then
    export "$QWEN_API_KEY_ENV=$QWEN_API_KEY"
  fi
  if [[ -z "${!QWEN_API_KEY_ENV:-}" ]]; then
    echo "ERROR: API key env '$QWEN_API_KEY_ENV' is empty." >&2
    exit 1
  fi
else
  if [[ -n "$QWEN_MODEL" && ! -e "$QWEN_MODEL" ]]; then
    echo "ERROR: local Qwen model not found: $QWEN_MODEL" >&2
    echo "Hint: bundle/restore weights_qwen_local_optional to @CKPTS@/public_ckpts/model/Qwen3-VL-32B-Instruct, or run with --qwen-backend api and set $QWEN_API_KEY_ENV." >&2
    exit 1
  fi
fi

export MOTION324_CKPT_ROOT="${MOTION324_CKPT_ROOT:-$MOTION324_CKPT_ROOT}"
export HY3DGEN_MODELS="${HY3DGEN_MODELS:-$HY3DGEN_MODELS_DEFAULT}"
export BLENDER_BIN="${BLENDER_BIN:-$BLENDER_BIN}"

if [[ ${#STEPS[@]} -eq 0 ]]; then
  usage
  exit 1
fi

# Turnkey handoff mode: allow running with only step numbers after unpacking.
# Prefer a deterministic bundled default video, then fall back to the first video
# under VIDEO_ROOT. Explicit --name/--video still take precedence.
if [[ -z "${NAME}" && -z "${VIDEO}" ]]; then
  if [[ -f "$DEFAULT_VIDEO" ]]; then
    VIDEO="$DEFAULT_VIDEO"
    echo "[Auto] No --video/--name provided; using DEFAULT_VIDEO=$VIDEO"
  else
    auto_video="$(find "$VIDEO_ROOT" -type f \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.mkv' \) 2>/dev/null | sort | head -n1 || true)"
    if [[ -n "$auto_video" ]]; then
      VIDEO="$auto_video"
      echo "[Auto] No --video/--name provided; using first video under VIDEO_ROOT=$VIDEO"
    else
      echo "ERROR: please pass --name or --video, or bundle a default video at: $DEFAULT_VIDEO" >&2
      usage
      exit 1
    fi
  fi
fi

if [[ -z "${VIDEO}" ]]; then
  if [[ "${NAME}" =~ ^v([0-9]+)$ ]]; then
    scene_id="${BASH_REMATCH[1]}"
    VIDEO="${VIDEO_ROOT}/scene${scene_id}/${NAME}.mp4"
  else
    VIDEO="${VIDEO_ROOT}/${NAME}.mp4"
  fi
fi

if [[ -z "${NAME}" ]]; then
  NAME="$(basename "$VIDEO")"
  NAME="${NAME%.*}"
fi

VIDEO_BASENAME="$(basename "$VIDEO")"
VIDEO_BASENAME="${VIDEO_BASENAME%.*}"
if [[ "${VIDEO_BASENAME}" != "${NAME}" ]]; then
  echo "ERROR: --name (${NAME}) and --video basename (${VIDEO_BASENAME}) mismatch." >&2
  exit 1
fi

if [[ ! -f "${VIDEO}" ]]; then
  echo "ERROR: video not found: ${VIDEO}" >&2
  if [[ "$VIDEO_EXPLICIT" == "0" ]]; then
    echo "Hint: pass --video explicitly, or check --video-root/--name." >&2
  fi
  exit 1
fi

OUT_BASE="$OUT"

if [[ "$WORKSPACE_NEW_EXPLICIT" == "1" ]]; then
  case "$WORKSPACE_NEW" in
    0|false|False|FALSE|no|No|NO|off|Off|OFF)
      WORKSPACE_NEW="0"
      ;;
    1|true|True|TRUE|yes|Yes|YES|on|On|ON)
      WORKSPACE_NEW="1"
      ;;
    *)
      echo "ERROR: --new-workspace must be 0|1 (got: $WORKSPACE_NEW)" >&2
      exit 1
      ;;
  esac
fi

WORKSPACE_KEY="$(printf '%s|%s' "$VIDEO" "$NAME" | sha1sum | awk '{print $1}' | cut -c1-12)"
local_workspace_idx="${OUT_BASE}/_ws_idx"
WORKSPACE_POINTER_FILE="${local_workspace_idx}/${NAME}_${WORKSPACE_KEY}.txt"

if [[ -n "$WORKSPACE_ROOT" ]]; then
  OUT="$WORKSPACE_ROOT"
else
  workspace_from_run=""
  if [[ -n "$RUN_DIR" ]]; then
    marker_file="${RUN_DIR}/.onepose_workspace_root"
    if [[ -f "$marker_file" ]]; then
      workspace_from_run="$(head -n1 "$marker_file" | tr -d '\r')"
    fi
    if [[ -z "$workspace_from_run" ]]; then
      # Backward compatibility: old jobs wrote directly under OUT_BASE.
      if [[ -f "${OUT_BASE}/recon_ready/${NAME}/pipeline_config.json" || -f "${OUT_BASE}/metadata/${NAME}_mask_summary.json" ]]; then
        workspace_from_run="$OUT_BASE"
      fi
    fi
  fi

  latest_workspace=""
  # When --run-dir is provided and has marker info, prefer that workspace root
  # to avoid mismatching OUT with an older/newer pointer entry.
  if [[ -n "$workspace_from_run" ]]; then
    latest_workspace="$workspace_from_run"
  elif [[ -f "$WORKSPACE_POINTER_FILE" ]]; then
    latest_workspace="$(head -n1 "$WORKSPACE_POINTER_FILE" | tr -d '\r')"
  fi

  auto_new_workspace="0"
  if [[ -z "$RUN_DIR" ]]; then
    for s in "${STEPS[@]}"; do
      if [[ "$s" == "1" ]]; then
        auto_new_workspace="1"
        break
      fi
    done
  fi

  create_new_workspace="$auto_new_workspace"
  if [[ "$WORKSPACE_NEW_EXPLICIT" == "1" ]]; then
    create_new_workspace="$WORKSPACE_NEW"
  fi

  if [[ "$create_new_workspace" == "1" || -z "$latest_workspace" ]]; then
    ws_ts="$(date '+%Y%m%d_%H%M%S')"
    OUT="${OUT_BASE}/ws/${NAME}_${ws_ts}_${WORKSPACE_KEY}"
  else
    OUT="$latest_workspace"
  fi

fi

mkdir -p "$local_workspace_idx"
printf '%s\n' "$OUT" >"$WORKSPACE_POINTER_FILE"

STATE_JSON="${OUT}/metadata/${NAME}_step_state.json"
ERROR_LOG="${OUT}/metadata/${NAME}_step_errors.log"
STEP_LOG_DIR="${OUT}/logs/${NAME}"

mkdir -p "${OUT}/metadata"
mkdir -p "${STEP_LOG_DIR}"

state_get() {
  local key="$1"
  python3 - "$STATE_JSON" "$key" <<PY
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
k = sys.argv[2]
if not p.exists():
    print("")
    raise SystemExit
try:
    d = json.loads(p.read_text())
except Exception:
    print("")
    raise SystemExit
v = d.get(k, "")
print(v if isinstance(v, str) else "")
PY
}

state_set() {
  local key="$1"
  local val="$2"
  python3 - "$STATE_JSON" "$key" "$val" <<PY
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
k = sys.argv[2]
v = sys.argv[3]
d = {}
if p.exists():
    try:
        d = json.loads(p.read_text())
    except Exception:
        d = {}
d[k] = v
p.write_text(json.dumps(d, indent=2))
print(f"[state] {k}={v}")
PY
}

record_step_error() {
  local step="$1"
  local rc="$2"
  local step_log="$3"
  local ts
  ts="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  {
    echo "[$ts] step=${step} rc=${rc}"
    echo "log=${step_log}"
    if [[ -f "$step_log" ]]; then
      tail -n 80 "$step_log"
    fi
    echo "----"
  } >>"$ERROR_LOG"
}

normalize_bool() {
  local raw="${1:-}"
  local v
  v="$(echo "$raw" | tr '[:upper:]' '[:lower:]')"
  case "$v" in
    1|true|yes|on)
      echo "1"
      ;;
    0|false|no|off)
      echo "0"
      ;;
    *)
      echo "ERROR: invalid boolean '$raw' (use true/false or 1/0)" >&2
      exit 1
      ;;
  esac
}

normalize_int() {
  local raw="${1:-}"
  if [[ "$raw" =~ ^-?[0-9]+$ ]]; then
    echo "$raw"
  else
    echo "ERROR: invalid integer '$raw'" >&2
    exit 1
  fi
}

normalize_float() {
  local raw="${1:-}"
  python3 - "$raw" <<'PY'
import math
import sys
raw = sys.argv[1]
try:
    value = float(raw)
except Exception:
    print(f"ERROR: invalid float '{raw}'", file=sys.stderr)
    raise SystemExit(1)
if not math.isfinite(value):
    print(f"ERROR: invalid float '{raw}'", file=sys.stderr)
    raise SystemExit(1)
print(repr(value))
PY
}

trim_spaces() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  echo "$s"
}

extract_single_csv_item() {
  local raw="$1"
  local out=()
  local item
  while IFS= read -r item; do
    [[ -n "$item" ]] && out+=("$item")
  done < <(parse_csv_items "$raw")
  if [[ "${#out[@]}" -ne 1 ]]; then
    echo "ERROR: requires exactly one object, got: '$raw'" >&2
    exit 1
  fi
  echo "${out[0]}"
}

parse_csv_items() {
  local raw="$1"
  IFS=',' read -r -a items <<<"$raw"
  local out=()
  local item
  for item in "${items[@]}"; do
    item="$(trim_spaces "$item")"
    if [[ -n "$item" ]]; then
      out+=("$item")
    fi
  done
  if [[ "${#out[@]}" -le 0 ]]; then
    echo "ERROR: requires at least one object, got: '$raw'" >&2
    exit 1
  fi
  printf '%s\n' "${out[@]}"
}

normalize_lock_static_mode() {
  local raw="${1:-}"
  local mode
  mode="$(echo "$raw" | tr '[:upper:]' '[:lower:]')"
  case "$mode" in
    full|all|1|true|yes|on)
      echo "full"
      ;;
    rot_only|rot|r|rotation|rotation_only)
      echo "rot_only"
      ;;
    off|none|0|false|no|disable|disabled)
      echo "off"
      ;;
    *)
      echo "ERROR: invalid lock-static mode '$raw' (use full|rot_only|off)" >&2
      exit 1
      ;;
  esac
}

normalize_label_category_mode() {
  local raw="${1:-}"
  local mode
  mode="$(echo "$raw" | tr '[:upper:]' '[:lower:]')"
  case "$mode" in
    legacy)
      echo "legacy"
      ;;
    single|single_pass|single-pass)
      echo "single_pass"
      ;;
    dual|dual_pass|dual-pass)
      echo "dual_pass"
      ;;
    *)
      echo "ERROR: invalid qwen label category mode '$raw' (use legacy|single|dual)" >&2
      exit 1
      ;;
  esac
}

normalize_flux_mode() {
  local raw="${1:-}"
  local mode
  mode="$(echo "$raw" | tr '[:upper:]' '[:lower:]')"
  case "$mode" in
    amodal|complete|completion)
      echo "amodal"
      ;;
    view|novel|novel_view|novel-view)
      echo "view"
      ;;
    *)
      echo "ERROR: invalid flux mode '$raw' (use amodal|view)" >&2
      exit 1
      ;;
  esac
}

normalize_flux_match_image_size() {
  local raw="${1:-}"
  local v
  v="$(echo "$raw" | tr '[:upper:]' '[:lower:]')"
  case "$v" in
    ""|none|null|-1)
      echo "none"
      ;;
    *)
      if [[ "$v" =~ ^[0-9]+$ ]]; then
        echo "$v"
      else
        echo "ERROR: invalid --flux-match-image-size '$raw' (use none or non-negative integer index)" >&2
        exit 1
      fi
      ;;
  esac
}

normalize_recon_backbone() {
  local raw="${1:-}"
  local v
  v="$(echo "$raw" | tr '[:upper:]' '[:lower:]')"
  case "$v" in
    ""|config|default|batch|batch_config)
      echo "config"
      ;;
    legacy|hi3dgen|amodal3r|uplegacy)
      # uplegacy = legacy 生成后端 + 升级版位姿链路(代码默认已启用)，配置见 config/batch_config_uplegacy.json
      echo "legacy"
      ;;
    trellis2|trellis.2|t2|viat2)
      echo "trellis2"
      ;;
    pixal3d|pix3d|pixal)
      echo "pixal3d"
      ;;
    *)
      echo "ERROR: invalid --recon-backbone '$raw' (use config|legacy|trellis2|pixal3d)" >&2
      exit 1
      ;;
  esac
}

MOTION_NORMALIZE_ZOOM_BOOL="$(normalize_bool "$MOTION_NORMALIZE_ZOOM")"
STEP18_UNLIT_TEXTURE_BOOL="$(normalize_bool "$STEP18_UNLIT_TEXTURE")"
DEFORM_LOCK_POSE_BOOL="$(normalize_bool "$DEFORM_LOCK_POSE")"
DEFORM_LOCK_MESH_BOOL="$(normalize_bool "$DEFORM_LOCK_MESH")"
DEFORM_EXPORT_VIDEO_FRAMES_BOOL="$(normalize_bool "$DEFORM_EXPORT_VIDEO_FRAMES")"
DEFORM_LOCK_FRAME_INT="$(normalize_int "$DEFORM_LOCK_FRAME")"
LOCK_STATIC_BOOL="$(normalize_bool "$LOCK_STATIC")"
PHYSICS_ENABLE_BOOL="$(normalize_bool "$PHYSICS_ENABLE")"
PHYSICS_ALLOW_DOWN_BOOL="$(normalize_bool "$PHYSICS_ALLOW_DOWN")"
PHYSICS_CONTACT_BOOL="$(normalize_bool "$PHYSICS_CONTACT")"
LOCK_STATIC_MODE_CANONICAL="$(normalize_lock_static_mode "$LOCK_STATIC_MODE")"
QWEN_LABEL_CATEGORY_ENABLE_BOOL="$(normalize_bool "$QWEN_LABEL_CATEGORY_ENABLE")"
QWEN_CATEGORY_PASS_BOOL="$(normalize_bool "$QWEN_CATEGORY_PASS")"
QWEN_CATEGORY_PASS_STRICT_BOOL="$(normalize_bool "$QWEN_CATEGORY_PASS_STRICT")"
QWEN_LABEL_CATEGORY_STRICT_BOOL="$(normalize_bool "$QWEN_LABEL_CATEGORY_STRICT")"
ADD_LABEL_OVERWRITE_CATEGORY_BOOL="$(normalize_bool "$ADD_LABEL_OVERWRITE_CATEGORY")"
QWEN_MAX_NEW_TOKENS_INT="$(normalize_int "$QWEN_MAX_NEW_TOKENS")"
QWEN_CATEGORY_MAX_NEW_TOKENS_INT="$(normalize_int "$QWEN_CATEGORY_MAX_NEW_TOKENS")"
SAM_MIN_OBJ_AREA_INT="$(normalize_int "$SAM_MIN_OBJ_AREA")"
RECON_BACKBONE_CANONICAL="$(normalize_recon_backbone "$RECON_BACKBONE")"
# uplegacy 升级版位姿链路 = romav2 匹配 + 零迭代 scale 恢复（static step6 与 deform step8 统一）。
# normalize 会把 uplegacy 折叠成 legacy，故用折叠前的原始值判断；用 ${VAR:-default}
# 保留命令行 export 覆盖能力。env 经 OPG_PY 子进程传到 recover_scale / recover_deform_scale。
if [[ "$(echo "$RECON_BACKBONE" | tr '[:upper:]' '[:lower:]')" == "uplegacy" \
      || "$(basename "$BATCH_CONFIG" | tr '[:upper:]' '[:lower:]')" == *uplegacy* ]]; then
  export OPG_MATCHER="${OPG_MATCHER:-romav2}"
  export OPG_SCALE_REFINE_ITERS="${OPG_SCALE_REFINE_ITERS:-0}"
  echo "[uplegacy] scale chain: OPG_MATCHER=$OPG_MATCHER OPG_SCALE_REFINE_ITERS=$OPG_SCALE_REFINE_ITERS (static+deform)"
fi
PLANE_NUM_INT="$(normalize_int "$PLANE_NUM")"
GRAVITY_SIGN_SAMPLES_INT="$(normalize_int "$GRAVITY_SIGN_SAMPLES")"
PHYSICS_ITERS_INT="$(normalize_int "$PHYSICS_ITERS")"
PLANE_BOTTOM_FLOAT="$(normalize_float "$PLANE_BOTTOM")"
PHYSICS_BOTTOM_FLOAT="$(normalize_float "$PHYSICS_BOTTOM")"
PHYSICS_MAX_DROP_FLOAT="$(normalize_float "$PHYSICS_MAX_DROP")"
CONTINUE_ON_ERROR_BOOL="$(normalize_bool "$CONTINUE_ON_ERROR")"
RERUN_ONLY_FAILED_BOOL="$(normalize_bool "$RERUN_ONLY_FAILED")"
RERUN_USE_FLUX_REF_BOOL="$(normalize_bool "$RERUN_USE_FLUX_REF")"
RERUN_ANCHOR_FRAME_INT="$(normalize_int "$RERUN_ANCHOR_FRAME")"
FLUX_MODE_CANONICAL="$(normalize_flux_mode "$FLUX_MODE")"
FLUX_SEED_INT="$(normalize_int "$FLUX_SEED")"
FLUX_OUT_WIDTH_INT="$(normalize_int "$FLUX_OUT_WIDTH")"
FLUX_OUT_HEIGHT_INT="$(normalize_int "$FLUX_OUT_HEIGHT")"
FLUX_MATCH_IMAGE_SIZE_CANONICAL="$(normalize_flux_match_image_size "$FLUX_MATCH_IMAGE_SIZE")"
FLUX_USE_RGB_CROP_REF_BOOL="$(normalize_bool "$FLUX_USE_RGB_CROP_REF")"
if [[ "$QWEN_MAX_NEW_TOKENS_INT" -le 0 ]]; then
  echo "ERROR: --qwen-max-new-tokens must be > 0 (got: $QWEN_MAX_NEW_TOKENS_INT)" >&2
  exit 1
fi
if [[ "$QWEN_CATEGORY_MAX_NEW_TOKENS_INT" -le 0 ]]; then
  echo "ERROR: --qwen-category-max-new-tokens must be > 0 (got: $QWEN_CATEGORY_MAX_NEW_TOKENS_INT)" >&2
  exit 1
fi
if [[ "$SAM_MIN_OBJ_AREA_INT" -le 0 ]]; then
  echo "ERROR: --sam-min-obj-area must be > 0 (got: $SAM_MIN_OBJ_AREA_INT)" >&2
  exit 1
fi
if [[ "$PLANE_NUM_INT" -le 0 ]]; then
  echo "ERROR: --plane-num must be > 0 (got: $PLANE_NUM_INT)" >&2
  exit 1
fi
if [[ "$GRAVITY_SIGN_SAMPLES_INT" -le 0 ]]; then
  echo "ERROR: --gravity-sign-samples must be > 0 (got: $GRAVITY_SIGN_SAMPLES_INT)" >&2
  exit 1
fi
if [[ "$PHYSICS_ITERS_INT" -le 0 ]]; then
  echo "ERROR: --physics-iters must be > 0 (got: $PHYSICS_ITERS_INT)" >&2
  exit 1
fi
if [[ "$RERUN_ANCHOR_FRAME_INT" -lt -1 ]]; then
  echo "ERROR: --rerun-anchor-frame must be >= -1 (-1 means use batch config; got: $RERUN_ANCHOR_FRAME_INT)" >&2
  exit 1
fi
if [[ "$STEP18_DEFORM_FRAMES_DIR" != "world_mesh_frames" && "$STEP18_DEFORM_FRAMES_DIR" != "world_mesh_frames_physics" ]]; then
  echo "ERROR: --step18-deform-frames-dir must be world_mesh_frames or world_mesh_frames_physics (got: $STEP18_DEFORM_FRAMES_DIR)" >&2
  exit 1
fi
if [[ "$DEFORM_BACKEND" != "motion324" ]]; then
  echo "ERROR: --deform-backend must be motion324 (got: $DEFORM_BACKEND). ActionMesh 后端已从 OVOW 发布中移除。" >&2
  exit 1
fi
if [[ "$FLUX_OUT_WIDTH_INT" -le 0 || "$FLUX_OUT_HEIGHT_INT" -le 0 ]]; then
  echo "ERROR: --flux-width/--flux-height must be > 0 (got: ${FLUX_OUT_WIDTH_INT}x${FLUX_OUT_HEIGHT_INT})" >&2
  exit 1
fi
if [[ -n "$RERUN_REF_MAP" && ! -f "$RERUN_REF_MAP" ]]; then
  echo "ERROR: --rerun-ref-map file not found: $RERUN_REF_MAP" >&2
  exit 1
fi
if [[ "$RERUN_USE_FLUX_REF_BOOL" == "1" ]]; then
  if [[ -n "$RERUN_REF_MAP" ]]; then
    echo "ERROR: --flux and --rerun-ref-map cannot be used together." >&2
    exit 1
  fi
  if [[ -n "$RERUN_REF_IMAGE" ]]; then
    echo "ERROR: --flux and --ref-image cannot be used together." >&2
    exit 1
  fi
  if [[ -z "$RERUN_OBJECTS" ]]; then
    echo "ERROR: --flux requires --rerun-objects with one or more objects." >&2
    exit 1
  fi
  parse_csv_items "$RERUN_OBJECTS" >/dev/null
fi
if [[ -n "$RERUN_REF_IMAGE" ]]; then
  if [[ -n "$RERUN_REF_MAP" ]]; then
    echo "ERROR: --ref-image and --rerun-ref-map cannot be used together." >&2
    exit 1
  fi
  if [[ ! -f "$RERUN_REF_IMAGE" ]]; then
    echo "ERROR: --ref-image file not found: $RERUN_REF_IMAGE" >&2
    exit 1
  fi
  if [[ -z "$RERUN_OBJECTS" ]]; then
    echo "ERROR: --ref-image requires --rerun-objects with exactly one object." >&2
    exit 1
  fi
  RERUN_SINGLE_OBJECT="$(extract_single_csv_item "$RERUN_OBJECTS")"
fi

if [[ "$LOCK_STATIC_MODE_EXPLICIT" != "1" ]]; then
  if [[ "$LOCK_STATIC_BOOL" == "1" ]]; then
    LOCK_STATIC_MODE_CANONICAL="full"
  else
    LOCK_STATIC_MODE_CANONICAL="off"
  fi
elif [[ "$LOCK_STATIC_EXPLICIT" == "1" ]]; then
  echo "[WARN] Both --lock-static and --lock-static-mode were set; using --lock-static-mode=${LOCK_STATIC_MODE_CANONICAL}."
fi

if [[ "$LOCK_STATIC_MODE_CANONICAL" == "off" ]]; then
  LOCK_STATIC_ENABLED_BOOL="0"
else
  LOCK_STATIC_ENABLED_BOOL="1"
fi

QWEN_LABEL_CATEGORY_MODE_CANONICAL="$(normalize_label_category_mode "$QWEN_LABEL_CATEGORY_MODE")"
QWEN_LABEL_CATEGORY_MODE_EFFECTIVE="$QWEN_LABEL_CATEGORY_MODE_CANONICAL"
if [[ "$QWEN_LABEL_CATEGORY_ENABLE_BOOL" == "0" ]]; then
  QWEN_LABEL_CATEGORY_MODE_EFFECTIVE="legacy"
fi

if [[ "$QWEN_LABEL_CATEGORY_MODE_EFFECTIVE" == "dual_pass" ]]; then
  QWEN_CATEGORY_PASS_EFFECTIVE="1"
else
  QWEN_CATEGORY_PASS_EFFECTIVE="0"
fi
QWEN_CATEGORY_PASS_STRICT_EFFECTIVE="$QWEN_LABEL_CATEGORY_STRICT_BOOL"

if [[ "$QWEN_CATEGORY_PASS_BOOL" == "1" && "$QWEN_LABEL_CATEGORY_MODE_EFFECTIVE" != "dual_pass" ]]; then
  echo "[WARN] --qwen-category-pass is deprecated and ignored. Use --qwen-label-category-mode dual."
fi
if [[ "$QWEN_CATEGORY_PASS_STRICT_BOOL" != "$QWEN_LABEL_CATEGORY_STRICT_BOOL" ]]; then
  echo "[WARN] --qwen-category-pass-strict is deprecated and ignored. Use --qwen-label-category-strict."
fi

write_run_workspace_marker() {
  local run_dir="$1"
  if [[ -z "$run_dir" || ! -d "$run_dir" ]]; then
    return
  fi
  printf '%s\n' "$OUT" >"${run_dir}/.onepose_workspace_root" || true
}

resolve_run_dir() {
  if [[ -n "${RUN_DIR}" ]]; then
    write_run_workspace_marker "$RUN_DIR"
    return
  fi
  RUN_DIR="$(state_get run_dir)"
  if [[ -z "${RUN_DIR}" ]]; then
    echo "ERROR: RUN_DIR not set. Please run step 6 first or pass --run-dir." >&2
    exit 1
  fi
  write_run_workspace_marker "$RUN_DIR"
}

get_effective_config() {
  local cfg_state cfg_effective cfg_main
  cfg_main="$OUT/recon_ready/$NAME/pipeline_config.json"
  cfg_state="$(state_get effective_config)"
  if [[ -n "$cfg_state" && -f "$cfg_state" ]]; then
    echo "$cfg_state"
    return
  fi
  cfg_effective="$OUT/recon_ready/$NAME/pipeline_config_effective.json"
  if [[ -f "$cfg_effective" ]]; then
    echo "$cfg_effective"
    return
  fi
  echo "$cfg_main"
}

prepare_step6_batch_config() {
  local backbone="$1"
  local cfg_out="$OUT/recon_ready/$NAME/batch_config_step6_${backbone}.json"
  if [[ "$backbone" == "config" ]]; then
    echo "$BATCH_CONFIG"
    return
  fi

  "$OPG_PY" - "$BATCH_CONFIG" "$cfg_out" "$backbone" <<'PY'
import json
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
backbone = sys.argv[3]

cfg = json.loads(src.read_text(encoding="utf-8"))
generation = cfg.setdefault("generation", {})
generation["model_type"] = backbone

dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
print(dst)
PY
}

choose_plane_pcd() {
  local pcd_main="$RUN_DIR/scene_point_cloud_frame_all.ply"
  local pcd_alt="$RUN_DIR/combined_scene_objects.ply"
  if [[ -f "$pcd_main" ]]; then
    echo "$pcd_main"
    return
  fi
  if [[ -f "$pcd_alt" ]]; then
    echo "[Warn] scene_point_cloud_frame_all.ply missing; fallback to combined_scene_objects.ply" >&2
    echo "$pcd_alt"
    return
  fi
  echo "$pcd_main"
}

default_step15_hdr_path() {
  echo "$RUN_DIR/lighting/scene_intrinsic_hdr.exr"
}

resolve_step18_hdr_path() {
  local hdr_path="${STEP18_HDR:-}"
  if [[ -z "$hdr_path" ]]; then
    echo ""
    return
  fi
  if [[ "$hdr_path" == "auto" ]]; then
    hdr_path="$(default_step15_hdr_path)"
  fi
  if [[ ! -f "$hdr_path" ]]; then
    echo "ERROR: HDR EXR not found: $hdr_path" >&2
    exit 1
  fi
  echo "$hdr_path"
}

compute_rgb_select_expr() {
  local video_path="$1"
  local target_frames="$2"
  local sample_stride="${3:-0}"
  "$OPG_PY" - "$video_path" "$target_frames" "$sample_stride" <<'PY'
import cv2
import numpy as np
import sys

video_path = sys.argv[1]
target = max(1, int(sys.argv[2]))
try:
    stride = int(sys.argv[3])
except Exception:
    stride = 0

cap = cv2.VideoCapture(video_path)
src_frames = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
cap.release()
if src_frames <= 0:
    src_frames = target

if stride > 0:
    idx = [i * stride for i in range(target) if (i * stride) < src_frames]
elif src_frames >= target:
    idx = np.rint(np.linspace(0, src_frames - 1, target)).astype(int)
    idx = np.clip(idx, 0, src_frames - 1)
    # select() cannot duplicate frames; keep unique increasing indices.
    uniq = []
    seen = set()
    for v in idx.tolist():
        if v not in seen:
            uniq.append(v)
            seen.add(v)
    if len(uniq) < target:
        remain = [i for i in range(src_frames) if i not in seen]
        if remain:
            need = target - len(uniq)
            fill = np.rint(np.linspace(0, len(remain) - 1, need)).astype(int)
            for p in fill.tolist():
                uniq.append(remain[p])
    idx = sorted(uniq)[:target]
else:
    idx = list(range(src_frames))

parts = [f"eq(n,{i})" for i in idx]
expr = "+".join(parts) if parts else "not(mod(n,1))"
print(expr)
print(len(idx))
print(src_frames)
print(idx[0] if idx else -1)
print(idx[-1] if idx else -1)
PY
}

write_effective_config_from_step6() {
  local run_dir="$1"
  local cfg_in="$OUT/recon_ready/$NAME/pipeline_config.json"
  local cfg_out="$OUT/recon_ready/$NAME/pipeline_config_effective.json"
  local err_json="$run_dir/object_errors_step6.json"
  local step6_batch_config
  step6_batch_config="$(state_get step6_batch_config)"
  if [[ ! -f "$cfg_in" ]]; then
    return
  fi

  "$OPG_PY" - "$cfg_in" "$cfg_out" "$err_json" "$run_dir" "$step6_batch_config" <<'PY'
import json
import sys
from pathlib import Path

cfg_in = Path(sys.argv[1])
cfg_out = Path(sys.argv[2])
err_json = Path(sys.argv[3])
run_dir = Path(sys.argv[4])
step6_batch_config = sys.argv[5].strip() if len(sys.argv) > 5 else ""

cfg = json.loads(cfg_in.read_text(encoding="utf-8"))
if step6_batch_config:
    cfg["batch_config"] = str(Path(step6_batch_config).resolve())
failed_names = set()
if err_json.exists():
    try:
        payload = json.loads(err_json.read_text(encoding="utf-8"))
    except Exception:
        payload = {}
    for item in payload.get("failed_objects", []):
        name = str(item.get("name", "")).strip()
        if name:
            failed_names.add(name)
    for name in payload.get("failed_names", []):
        n = str(name).strip()
        if n:
            failed_names.add(n)

objects = cfg.get("objects", [])
if not isinstance(objects, list):
    objects = []

kept = []
dropped = []
for obj in objects:
    name = str(obj.get("name") or obj.get("id") or "").strip()
    category = str(obj.get("category", "")).strip().lower()
    if name and name in failed_names:
        dropped.append((name, "failed_in_step6"))
        continue
    # Drop broken rigid/static objects so later steps don't crash.
    if name and category in {"static", "rigid"}:
        pose_dir = run_dir / "objects" / name / "pose_result"
        has_pose = (pose_dir / "poses.json").exists() or (pose_dir / "poses_locked.json").exists()
        if not has_pose:
            dropped.append((name, "missing_pose_result"))
            continue
    kept.append(obj)

cfg["objects"] = kept
cfg_out.parent.mkdir(parents=True, exist_ok=True)
cfg_out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"[effective-config] wrote {cfg_out} (kept={len(kept)}, dropped={len(dropped)})")
for name, reason in dropped:
    print(f"[effective-config]  drop {name}: {reason}")
PY

  if [[ -f "$cfg_out" ]]; then
    state_set effective_config "$cfg_out"
  fi
  if [[ -f "$err_json" ]]; then
    state_set step6_error_report "$err_json"
  fi
}

sync_pipeline_categories() {
  local summary="$OUT/metadata/${NAME}_mask_summary.json"
  local cfg_main="$OUT/recon_ready/$NAME/pipeline_config.json"
  local cfg_eff="$OUT/recon_ready/$NAME/pipeline_config_effective.json"
  if [[ ! -f "$summary" || ! -f "$cfg_main" ]]; then
    return
  fi
  local cfg_list=("$cfg_main")
  if [[ -f "$cfg_eff" ]]; then
    cfg_list+=("$cfg_eff")
  fi
  python3 - "$summary" "${cfg_list[@]}" <<'PY'
import json
import sys
from pathlib import Path

summary_path = Path(sys.argv[1])
cfg_paths = [Path(x) for x in sys.argv[2:]]
summary = json.loads(summary_path.read_text(encoding="utf-8"))

cat_by_name = {}
for o in summary.get("objects", []):
    n = o.get("name")
    c = o.get("category")
    if isinstance(n, str) and n and isinstance(c, str) and c:
        cat_by_name[n] = c

for cfg_path in cfg_paths:
    if not cfg_path.exists():
        continue
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    changed = []
    for o in cfg.get("objects", []):
        n = o.get("name")
        if n in cat_by_name and o.get("category") != cat_by_name[n]:
            changed.append((n, o.get("category"), cat_by_name[n]))
            o["category"] = cat_by_name[n]
    if changed:
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[sync] Updated categories in", cfg_path)
        for n, old, new in changed:
            print(f"[sync]  {n}: {old} -> {new}")
PY
}

get_tracker_sample_stride() {
  local cfg="$OUT/recon_ready/$NAME/pipeline_config.json"
  local fallback="$BATCH_CONFIG"
  if [[ ! -f "$cfg" ]]; then
    echo "1"
    return
  fi

  python3 - "$cfg" "$fallback" <<'PY'
import json
import pathlib
import sys

cfg_path = pathlib.Path(sys.argv[1])
fallback = pathlib.Path(sys.argv[2])
stride = 1

try:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
except Exception:
    print("1")
    raise SystemExit

batch_cfg = cfg.get("batch_config")
batch_path = None
if isinstance(batch_cfg, str) and batch_cfg.strip():
    batch_path = pathlib.Path(batch_cfg.strip())
    if not batch_path.is_absolute():
        batch_path = (cfg_path.parent / batch_path).resolve()
elif fallback.exists():
    batch_path = fallback

if batch_path is not None and batch_path.exists():
    try:
        payload = json.loads(batch_path.read_text(encoding="utf-8"))
        stride = int(payload.get("tracker", {}).get("sample_stride", 1) or 1)
    except Exception:
        stride = 1

print(str(max(1, stride)))
PY
}

lock_static_poses() {
  local run_dir="$1"
  local cfg
  cfg="$(get_effective_config)"
  if [[ "$LOCK_STATIC_ENABLED_BOOL" != "1" ]]; then
    return
  fi
  if [[ ! -d "$run_dir" || ! -f "$cfg" ]]; then
    return
  fi

  "$OPG_PY" - "$run_dir" "$cfg" "$LOCK_STATIC_MODE_CANONICAL" <<'PY'
import json, sys
from pathlib import Path
import cv2
import numpy as np

run_dir = Path(sys.argv[1])
cfg_path = Path(sys.argv[2])
lock_mode = str(sys.argv[3]).strip().lower()
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

static_names = {
    str(o.get("name"))
    for o in cfg.get("objects", [])
    if str(o.get("category", "")).lower() == "static"
}
objects_root = run_dir / "objects"
if not objects_root.exists():
    raise SystemExit(0)

for obj_dir in objects_root.iterdir():
    if not obj_dir.is_dir() or obj_dir.name not in static_names:
        continue
    pose_path = obj_dir / "pose_result" / "poses.json"
    if not pose_path.exists():
        continue
    poses = json.loads(pose_path.read_text(encoding="utf-8"))
    frame_ids = sorted(int(k) for k in poses.keys() if str(k).isdigit())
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
    anchor = np.asarray(poses[str(best_frame)], dtype=np.float64)
    if anchor.shape != (4, 4):
        print(f"[lock-static] skip {obj_dir.name}: invalid anchor pose shape {anchor.shape}")
        continue

    if lock_mode == "full":
        locked = {str(fid): poses[str(best_frame)] for fid in frame_ids}
    elif lock_mode == "rot_only":
        locked = {}
        anchor_R = anchor[:3, :3]
        for fid in frame_ids:
            src = np.asarray(poses[str(fid)], dtype=np.float64)
            if src.shape != (4, 4):
                continue
            out_pose = src.copy()
            out_pose[:3, :3] = anchor_R
            out_pose[3, :] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            locked[str(fid)] = out_pose.tolist()
        if not locked:
            print(f"[lock-static] skip {obj_dir.name}: no valid poses for rot_only lock")
            continue
    else:
        print(f"[lock-static] skip {obj_dir.name}: unsupported mode {lock_mode}")
        continue

    out = pose_path.parent / "poses_locked.json"
    out.write_text(json.dumps(locked, indent=2), encoding="utf-8")
    print(f"[lock-static] {obj_dir.name}: mode={lock_mode}, frame {best_frame} -> {out}")
PY
}

lock_deform_pose() {
  local obj_name="$1"
  local lock_frame="$2"
  local obj_root="$OUT/motion324_outputs/$NAME/$obj_name"
  local world_json="$obj_root/poses_fp_world.json"
  local cam_json="$obj_root/poses_fp_cam.json"
  local mask_dir="$OUT/masks/$NAME/$obj_name"

  if [[ ! -f "$world_json" ]]; then
    echo "[lock-deform] skip $obj_name: missing $world_json"
    return
  fi

  "$OPG_PY" - "$world_json" "$cam_json" "$mask_dir" "$obj_root" "$obj_name" "$lock_frame" <<'PY'
import json
import sys
from pathlib import Path

import cv2

world_path = Path(sys.argv[1])
cam_path = Path(sys.argv[2])
mask_dir = Path(sys.argv[3])
obj_root = Path(sys.argv[4])
obj_name = sys.argv[5]
lock_frame = int(sys.argv[6])


def load_pose(path: Path):
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


world_current = load_pose(world_path)
if not world_current:
    print(f"[lock-deform] skip {obj_name}: invalid world poses")
    raise SystemExit(0)

world_backup_path = world_path.with_suffix(world_path.suffix + ".before_lock.json")
world_backup = load_pose(world_backup_path)
world_source = world_backup if world_backup else world_current
world_source_tag = "before_lock" if world_backup else "current"

keys = [k for k in world_source.keys() if str(k).lstrip("-").isdigit()]
if keys:
    keys = sorted(keys, key=lambda x: int(x))
else:
    keys = sorted(world_source.keys())
if not keys:
    print(f"[lock-deform] skip {obj_name}: empty pose keys")
    raise SystemExit(0)

anchor = keys[0]
best_area = -1
anchor_source = "auto_max_mask"

if lock_frame >= 0:
    if str(lock_frame) in world_source:
        anchor = str(lock_frame)
    else:
        candidates = []
        for k in keys:
            try:
                candidates.append((abs(int(k) - lock_frame), k))
            except Exception:
                pass
        if candidates:
            candidates.sort(key=lambda x: x[0])
            anchor = candidates[0][1]
    anchor_source = f"manual:{lock_frame}"
else:
    if mask_dir.exists():
        for k in keys:
            try:
                fid = int(k)
            except Exception:
                continue
            mp = mask_dir / f"frame_{fid:06d}.png"
            if not mp.exists():
                continue
            mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            area = int((mask > 0).sum())
            if area > best_area:
                best_area = area
                anchor = k

# Report chosen anchor mask area when available.
if mask_dir.exists():
    try:
        fid = int(anchor)
        mp = mask_dir / f"frame_{fid:06d}.png"
        if mp.exists():
            mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                best_area = int((mask > 0).sum())
    except Exception:
        pass


def lock_pose(path: Path, data):
    if not data:
        return
    anchor_pose = data.get(anchor)
    if anchor_pose is None:
        anchor_pose = data[next(iter(data.keys()))]
    backup = path.with_suffix(path.suffix + ".before_lock.json")
    if not backup.exists():
        backup.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    locked = {k: anchor_pose for k in data.keys()}
    path.write_text(json.dumps(locked, indent=2, ensure_ascii=False), encoding="utf-8")


lock_pose(world_path, world_source)
cam_current = load_pose(cam_path)
cam_backup = load_pose(cam_path.with_suffix(cam_path.suffix + ".before_lock.json"))
cam_source = cam_backup if cam_backup else cam_current
lock_pose(cam_path, cam_source)

pose_dir = obj_root / "pose_result"
pose_dir.mkdir(parents=True, exist_ok=True)
if world_path.exists():
    txt = world_path.read_text(encoding="utf-8")
    (pose_dir / "poses_fp_world.json").write_text(txt, encoding="utf-8")
    (pose_dir / "poses_world.json").write_text(txt, encoding="utf-8")
if cam_path.exists():
    txt = cam_path.read_text(encoding="utf-8")
    (pose_dir / "poses_fp_cam.json").write_text(txt, encoding="utf-8")
    (pose_dir / "poses.json").write_text(txt, encoding="utf-8")

area_info = str(best_area) if best_area >= 0 else "n/a"
print(
    f"[lock-deform] {obj_name}: anchor={anchor} ({anchor_source}), "
    f"mask_area={area_info}, world_source={world_source_tag}"
)
PY
}

get_video_fps_from_summary() {
  local summary="$OUT/metadata/${NAME}_mask_summary.json"
  if [[ ! -f "$summary" ]]; then
    echo "10.0"
    return
  fi
  python3 - "$summary" <<'PY'
import json
import sys
try:
    data = json.load(open(sys.argv[1], "r", encoding="utf-8"))
    fps = float(data.get("fps", 10.0) or 10.0)
except Exception:
    fps = 10.0
print(f"{fps:.6f}")
PY
}

transcode_video_h264_inplace() {
  local in_video="$1"
  if [[ ! -f "$in_video" ]]; then
    return 0
  fi
  "$OPG_PY" - "$in_video" <<'PY'
import shutil
import subprocess
import sys
from pathlib import Path

in_path = Path(sys.argv[1])
ffmpeg_bin = shutil.which("ffmpeg")
if not ffmpeg_bin:
    try:
        import imageio_ffmpeg  # type: ignore
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_bin = None

if not ffmpeg_bin:
    print(f"[Warn] Skip h264 transcode (ffmpeg unavailable): {in_path}")
    raise SystemExit(0)

tmp = in_path.with_name(in_path.stem + "_h264_tmp.mp4")
cmd = [
    ffmpeg_bin, "-y",
    "-i", str(in_path),
    "-c:v", "libx264",
    "-pix_fmt", "yuv420p",
    "-movflags", "+faststart",
    "-an",
    str(tmp),
]
try:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp.replace(in_path)
except Exception as ex:
    print(f"[Warn] h264 transcode failed: {in_path} ({ex})")
    if tmp.exists():
        tmp.unlink()
PY
}

render_locked_deform_video() {
  local obj_name="$1"
  local out_video="$OUT/motion324_outputs/$NAME/$obj_name/pose_result/normal_video_locked.mp4"
  local fps
  fps="$(get_video_fps_from_summary)"

  if ! PYTHONPATH="$REPO:${PYTHONPATH:-}" "$OPG_PY" \
      @ENGINE_DIR@/tools/render_deform_scale_video.py \
      --run-dir "$RUN_DIR" \
      --object-name "$obj_name" \
      --motion-output-root "$OUT/motion324_outputs" \
      --output "$out_video" \
      --fps "$fps"; then
    echo "[Warn] Failed to render locked deform video for $obj_name"
    return 0
  fi

  transcode_video_h264_inplace "$out_video"
  echo "[OK] Locked pose preview: $out_video"
}

lock_deform_world_mesh_frames() {
  local obj_name="$1"
  local lock_frame="$2"
  local world_dir="$OUT/motion324_outputs/$NAME/$obj_name/world_mesh_frames"
  if [[ ! -d "$world_dir" ]]; then
    echo "[lock-deform-mesh] skip $obj_name: missing $world_dir"
    return 0
  fi

  "$OPG_PY" - "$world_dir" "$obj_name" "$lock_frame" <<'PY'
import shutil
import sys
from pathlib import Path

world_dir = Path(sys.argv[1])
obj_name = sys.argv[2]
lock_frame = int(sys.argv[3])

frames = sorted(world_dir.glob("frame_*.obj"))
frame_ids = []
for p in frames:
    stem = p.stem
    part = stem.split("_")[-1]
    if part.isdigit():
        frame_ids.append((int(part), p))
if not frame_ids:
    print(f"[lock-deform-mesh] skip {obj_name}: no frame_*.obj in {world_dir}")
    raise SystemExit(0)

frame_ids.sort(key=lambda x: x[0])
anchor_id, anchor_path = frame_ids[0]
anchor_src = "first"
if lock_frame >= 0:
    best = min(frame_ids, key=lambda x: abs(x[0] - lock_frame))
    anchor_id, anchor_path = best
    anchor_src = f"manual:{lock_frame}"

copied = 0
for fid, out_path in frame_ids:
    if out_path.resolve() == anchor_path.resolve():
        continue
    shutil.copy2(anchor_path, out_path)
    copied += 1

print(
    f"[lock-deform-mesh] {obj_name}: anchor={anchor_id} ({anchor_src}), "
    f"frozen_frames={len(frame_ids)}, copied={copied}"
)
PY
}

step1_labels() {
  echo "[Step 1] Qwen labels"
  local qwen_args=(
    --video-path "$VIDEO"
    --mode labels
    --output-root "$OUT"
    --qwen-backend "$QWEN_BACKEND"
    --qwen-api-model "$QWEN_API_MODEL"
    --qwen-api-model-list "$QWEN_API_MODEL_LIST"
    --qwen-api-base-url "$QWEN_API_BASE_URL"
    --qwen-api-key-env "$QWEN_API_KEY_ENV"
    --max-new-tokens "$QWEN_MAX_NEW_TOKENS_INT"
    --qwen-label-category-mode "$QWEN_LABEL_CATEGORY_MODE_EFFECTIVE"
    --qwen-label-category-strict "$QWEN_LABEL_CATEGORY_STRICT_BOOL"
    --qwen-category-pass "$QWEN_CATEGORY_PASS_EFFECTIVE"
    --qwen-category-pass-strict "$QWEN_CATEGORY_PASS_STRICT_EFFECTIVE"
    --qwen-category-max-new-tokens "$QWEN_CATEGORY_MAX_NEW_TOKENS_INT"
    --keyframe-count 3
    --dynamic-source motion
    --default-dynamic-category rigid
    --batch-config "$BATCH_CONFIG"
  )
  if [[ -n "$QWEN_CATEGORY_API_MODEL" ]]; then
    qwen_args+=(--qwen-category-api-model "$QWEN_CATEGORY_API_MODEL")
  fi
  if [[ -n "$QWEN_LABEL_CATEGORY_MODEL" ]]; then
    qwen_args+=(--qwen-label-category-model "$QWEN_LABEL_CATEGORY_MODEL")
  fi
  if [[ -n "$QWEN_MODEL" ]]; then
    qwen_args+=(--qwen-model "$QWEN_MODEL")
  fi
  "$QWEN_PY" "$QWEN_SCRIPT" "${qwen_args[@]}"

  test -f "$OUT/metadata/${NAME}_labels.json"
  state_set labels_json "$OUT/metadata/${NAME}_labels.json"
}

step1_4_add_labels() {
  echo "[Step 1.4] Add labels json"
  local labels_json
  labels_json="$(state_get labels_json)"
  if [[ -z "$labels_json" ]]; then
    labels_json="$OUT/metadata/${NAME}_labels.json"
  fi
  if [[ ! -f "$labels_json" ]]; then
    echo "ERROR: labels json not found: $labels_json" >&2
    echo "Run step 1 first, or provide a workspace that already has labels." >&2
    exit 1
  fi

  local add_labels="$ADD_LABELS"
  if [[ -z "${add_labels// }" && -t 0 ]]; then
    read -r -p "Labels to add (comma-separated): " add_labels
  fi
  if [[ -z "${add_labels// }" ]]; then
    echo "ERROR: no labels provided. Pass --add-labels or type labels interactively." >&2
    exit 1
  fi

  local add_args=(
    @ENGINE_DIR@/tools/add_video_labels.py
    --labels-json "$labels_json"
    --add-labels "$add_labels"
    --default-category "$ADD_LABEL_CATEGORY"
    --print-json
  )
  if [[ "$ADD_LABEL_OVERWRITE_CATEGORY_BOOL" == "1" ]]; then
    add_args+=(--overwrite-category)
  fi
  "$OPG_PY" "${add_args[@]}"

  state_set labels_json "$labels_json"
}

step1_5_prune_labels() {
  echo "[Step 1.5] Prune labels json"
  local labels_json
  labels_json="$(state_get labels_json)"
  if [[ -z "$labels_json" ]]; then
    labels_json="$OUT/metadata/${NAME}_labels.json"
  fi
  if [[ ! -f "$labels_json" ]]; then
    echo "ERROR: labels json not found: $labels_json" >&2
    echo "Run step 1 first, or provide a workspace that already has labels." >&2
    exit 1
  fi

  local drop_labels="$PRUNE_LABELS"
  if [[ -z "${drop_labels// }" && -t 0 ]]; then
    read -r -p "Labels to remove (comma-separated): " drop_labels
  fi
  if [[ -z "${drop_labels// }" ]]; then
    echo "ERROR: no labels provided. Pass --prune-labels or type labels interactively." >&2
    exit 1
  fi

  "$OPG_PY" @ENGINE_DIR@/tools/prune_video_labels.py \
    --labels-json "$labels_json" \
    --drop-labels "$drop_labels" \
    --print-json

  state_set labels_json "$labels_json"
}

step2_masks() {
  echo "[Step 2] SAM3 masks"
  local sam_args=(
    --video-path "$VIDEO"
    --mode masks
    --labels-json "$OUT/metadata/${NAME}_labels.json"
    --output-root "$OUT"
    --qwen-label-category-mode "$QWEN_LABEL_CATEGORY_MODE_EFFECTIVE"
    --qwen-label-category-strict "$QWEN_LABEL_CATEGORY_STRICT_BOOL"
    --qwen-category-pass "$QWEN_CATEGORY_PASS_EFFECTIVE"
    --qwen-category-pass-strict "$QWEN_CATEGORY_PASS_STRICT_EFFECTIVE"
    --min-obj-area "$SAM_MIN_OBJ_AREA_INT"
    --sam3-ckpt "${SAM3_CKPT:-@SAM3_DIR@/checkpoints/sam3/sam3.pt}"
    --batch-config "$BATCH_CONFIG"
  )
  if [[ -n "${SAM3_SERVER_QUEUE:-}" ]]; then
    # SERVER_MODE:masks 走常驻 sam3-server(SAM3 已载,跨视频零重载)
    echo "[Step 2] 走常驻 sam3-server (queue=$SAM3_SERVER_QUEUE)"
    local argv_json
    argv_json="$(printf '%s\n' "${sam_args[@]}" | "$OPG_PY" -c 'import json,sys; print(json.dumps([l.rstrip("\n") for l in sys.stdin]))')"
    "$OPG_PY" "$REPO/tools/model_server/client.py" --queue "$SAM3_SERVER_QUEUE" --op masks \
      --args "{\"argv\": $argv_json, \"video_name\": \"$NAME\"}"
  else
    "$SAM3_PY" "$QWEN_SCRIPT" "${sam_args[@]}"
  fi

  test -f "$OUT/metadata/${NAME}_mask_summary.json"
  state_set mask_summary "$OUT/metadata/${NAME}_mask_summary.json"

  local obj_count
  obj_count="$("$OPG_PY" - "$OUT/metadata/${NAME}_mask_summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary_path = Path(sys.argv[1])
try:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
except Exception:
    print("-1")
    raise SystemExit
objs = summary.get("objects", [])
if not isinstance(objs, list):
    print("-1")
    raise SystemExit
print(len(objs))
PY
)"
  if [[ "$obj_count" == "-1" ]]; then
    echo "ERROR: invalid mask summary format: $OUT/metadata/${NAME}_mask_summary.json" >&2
    exit 1
  fi
  if [[ "$obj_count" -eq 0 ]]; then
    echo "ERROR: Step 2 produced 0 objects. Pipeline would fail at step 6." >&2
    echo "Hint: adjust labels/prompts (step 1) or lower --min-obj-area in qwen_sam3_video_masks.py run." >&2
    exit 1
  fi
}

step2_5_merge_mask_labels() {
  echo "[Step 2.5] Merge two label masks"
  local merge_labels="$MERGE_MASK_LABELS"
  local merge_category="$MERGE_MASK_CATEGORY"
  local merge_output_label="$MERGE_MASK_OUTPUT_LABEL"

  if [[ -z "${merge_labels// }" && -t 0 ]]; then
    read -r -p "Source labels to merge (exactly two, comma-separated): " merge_labels
  fi
  if [[ -z "${merge_labels// }" ]]; then
    echo "ERROR: no source labels provided. Pass --merge-mask-labels A,B." >&2
    exit 1
  fi

  if [[ -z "${merge_category// }" && -t 0 ]]; then
    read -r -p "Merged object category (static|rigid|deform): " merge_category
  fi
  if [[ -z "${merge_category// }" ]]; then
    echo "ERROR: no category provided. Pass --merge-mask-category static|rigid|deform." >&2
    exit 1
  fi

  local merge_args=(
    @ENGINE_DIR@/tools/merge_video_label_masks.py
    --workspace-root "$OUT"
    --scene-name "$NAME"
    --source-labels "$merge_labels"
    --category "$merge_category"
  )
  if [[ -n "${merge_output_label// }" ]]; then
    merge_args+=(--merged-label "$merge_output_label")
  fi
  "$OPG_PY" "${merge_args[@]}"

  state_set labels_json "$OUT/metadata/${NAME}_labels.json"
  state_set mask_summary "$OUT/metadata/${NAME}_mask_summary.json"
}

step3_build_motion_inputs() {
  echo "[Step 3] Build Motion324 deform inputs"
  local build_args=(
    @ENGINE_DIR@/tools/build_deform_videos.py
    --summary "$OUT/metadata/${NAME}_mask_summary.json"
    --output-root "$OUT/motion324_inputs"
    --video-path "$VIDEO"
  )
  if [[ "$MOTION_NORMALIZE_ZOOM_BOOL" == "1" ]]; then
    build_args+=(
      --normalize-zoom 1
      --normalize-target-ratio "$MOTION_NORMALIZE_TARGET_RATIO"
      --normalize-smooth "$MOTION_NORMALIZE_SMOOTH"
      --normalize-out-size "$MOTION_NORMALIZE_OUT_SIZE"
    )
  fi
  local manifest
  manifest="$($OPG_PY "${build_args[@]}")"

  echo "deform manifest: $manifest"
  test -f "$manifest"
  state_set deform_manifest "$manifest"
}

step4_run_motion324() {
  echo "[Step 4] Run Motion324"
  local deform_manifest
  deform_manifest="$(state_get deform_manifest)"
  if [[ -z "$deform_manifest" ]]; then
    deform_manifest="$OUT/motion324_inputs/$NAME/deform_manifest.json"
  fi
  if [[ ! -f "$deform_manifest" ]]; then
    echo "ERROR: deform manifest missing: $deform_manifest" >&2
    exit 1
  fi

  local obj_list=()
  mapfile -t obj_list < <("$OPG_PY" - "$deform_manifest" <<PY
import json, sys
d = json.load(open(sys.argv[1]))
for o in d.get("objects", []):
    print(o["name"] + "|" + o["video"])
PY
)

  if [[ "${#obj_list[@]}" -eq 0 ]]; then
    echo "[Step 4] No deform objects found."
    return
  fi

  local obj_entry=""
  local obj_name=""
  local obj_video=""
  for obj_entry in "${obj_list[@]}"; do
    IFS="|" read -r obj_name obj_video <<< "$obj_entry"
    [[ -z "$obj_name" ]] && continue
    echo "  - Motion324: $obj_name"
    PATH="$(dirname "$MOTION_PY"):$PATH" \
    bash "$MOTION324_ROOT/scripts/4D_from_video.sh" "$obj_video" --backend "$MOTION324_BACKEND"
  done
}

step5_scan_motion_outputs() {
  echo "[Step 5] Scan Motion324 outputs"
  "$OPG_PY" @ENGINE_DIR@/tools/scan_motion324_outputs.py \
    --input-root "$OUT/motion324_inputs" \
    --output-root "$OUT/motion324_outputs" \
    --video-name "$NAME" >/dev/null

  test -f "$OUT/motion324_outputs/$NAME/manifest.json"
  state_set motion_manifest "$OUT/motion324_outputs/$NAME/manifest.json"
}

step6_reconstruct_rigid() {
  echo "[Step 6] Run static+rigid pipeline (recon_backbone=${RECON_BACKBONE_CANONICAL})"
  sync_pipeline_categories
  local cfg_rigid="$OUT/recon_ready/$NAME/pipeline_config_rigid.json"
  local step6_batch_config
  step6_batch_config="$(prepare_step6_batch_config "$RECON_BACKBONE_CANONICAL")"

  "$OPG_PY" @ENGINE_DIR@/tools/filter_pipeline_config.py \
    --input "$OUT/recon_ready/$NAME/pipeline_config.json" \
    --output "$cfg_rigid" \
    --exclude-category deform \
    --drop-missing-masks

  local rigid_count
  rigid_count="$("$OPG_PY" - "$cfg_rigid" <<'PY'
import json
import sys

cfg = json.load(open(sys.argv[1], "r", encoding="utf-8"))
objs = cfg.get("objects", [])
print(len(objs) if isinstance(objs, list) else 0)
PY
)"
  if [[ "$rigid_count" -le 0 ]]; then
    echo "ERROR: no valid static/rigid objects remain after filtering masks." >&2
    echo "Hint: run step 2 to regenerate masks, or restore at least one masks/<obj>/frame_*.png." >&2
    exit 1
  fi

  "$OPG_PY" - "$cfg_rigid" "$step6_batch_config" <<'PY'
import json
import sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
batch_path = Path(sys.argv[2]).resolve()
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
cfg["batch_config"] = str(batch_path)
cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"[Step 6] batch_config={batch_path}")
PY
  state_set step6_recon_backbone "$RECON_BACKBONE_CANONICAL"
  state_set step6_batch_config "$step6_batch_config"

  local log="$OUT/${NAME}_recon.log"
  (
    cd "$REPO"
    if [[ -n "${OPG_SERVER_QUEUE:-}" ]]; then
      # SERVER_MODE:step6 走常驻 opg-server(模型已载,不再起新进程)
      echo "[Step 6] 走常驻 opg-server (queue=$OPG_SERVER_QUEUE)"
      "$OPG_PY" tools/model_server/client.py --queue "$OPG_SERVER_QUEUE" --op step6 \
        --args "{\"config\": \"$cfg_rigid\"}" | tee "$log"
    else
      "$OPG_PY" pipeline.py --config "$cfg_rigid" --continue-on-object-error 1 | tee "$log"
    fi
  )

  local run_root
  run_root="$(grep -m1 'Done. Output:' "$log" | sed 's/.*Done. Output: //')"
  if [[ -z "$run_root" ]]; then
    run_root="$(ls -1dt "$OUT"/video_pipeline_* | head -n1)"
  fi
  RUN_DIR="$run_root/$NAME"
  test -d "$RUN_DIR"
  write_run_workspace_marker "$RUN_DIR"
  write_effective_config_from_step6 "$RUN_DIR"
  state_set run_dir "$RUN_DIR"
  lock_static_poses "$RUN_DIR"
}

step7_plane_and_rigid_physics() {
  echo "[Step 7] Plane + rigid/static physics"
  sync_pipeline_categories
  resolve_run_dir
  local cfg_effective
  cfg_effective="$(get_effective_config)"
  local plane_pcd
  plane_pcd="$(choose_plane_pcd)"
  lock_static_poses "$RUN_DIR"

  "$OPG_PY" @ENGINE_DIR@/tools/fit_plane_align.py \
    --run-dir "$RUN_DIR" \
    --config "$cfg_effective" \
    --pcd "$plane_pcd" \
    --static-only \
    --num-planes "$PLANE_NUM_INT" \
    --bottom-percent "$PLANE_BOTTOM_FLOAT" \
    --gravity-sign-mode "$GRAVITY_SIGN_MODE" \
    --gravity-sign-samples "$GRAVITY_SIGN_SAMPLES_INT" \
    --camera-up-prior 1 \
    --camera-up-samples 5 \
    --out "$RUN_DIR/alignment_plane.json"

  if [[ "$PHYSICS_ENABLE_BOOL" != "1" ]]; then
    echo "[Step 7] Physics disabled; fitted plane only."
    return
  fi

  local phys_flags=()
  if [[ "$LOCK_STATIC_ENABLED_BOOL" == "1" ]]; then
    phys_flags+=(--use-locked-static)
  fi
  if [[ "$PHYSICS_ALLOW_DOWN_BOOL" == "1" ]]; then
    phys_flags+=(--allow-down)
  fi
  if [[ "$PHYSICS_CONTACT_BOOL" == "1" ]]; then
    phys_flags+=(--contact-objects)
  fi

  "$OPG_PY" @ENGINE_DIR@/tools/physics_project_z.py \
    --run-dir "$RUN_DIR" \
    --config "$cfg_effective" \
    --alignment "$RUN_DIR/alignment_plane.json" \
    --plane-z zero \
    --bottom-percent "$PHYSICS_BOTTOM_FLOAT" \
    --iters "$PHYSICS_ITERS_INT" \
    --max-drop "$PHYSICS_MAX_DROP_FLOAT" \
    "${phys_flags[@]}"
}

step8_deform_world_mesh() {
  echo "[Step 8] Deform pose + world mesh"
  sync_pipeline_categories
  resolve_run_dir

  local motion_manifest
  motion_manifest="$(state_get motion_manifest)"
  if [[ -z "$motion_manifest" ]]; then
    motion_manifest="$OUT/motion324_outputs/$NAME/manifest.json"
  fi
  if [[ ! -f "$motion_manifest" ]]; then
    echo "ERROR: motion manifest missing: $motion_manifest" >&2
    exit 1
  fi

  local obj_names=()
  mapfile -t obj_names < <("$OPG_PY" - "$motion_manifest" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for o in d.get("objects", []):
    print(o["name"])
PY
)

  if [[ "${#obj_names[@]}" -eq 0 ]]; then
    echo "[Step 8] No deform objects found."
    return
  fi

  if [[ ! -x "$BLENDER_BIN" ]]; then
    echo "ERROR: Blender not found: $BLENDER_BIN" >&2
    exit 1
  fi

  local mask_stride
  mask_stride="$(get_tracker_sample_stride)"
  echo "[Step 8] mask stride from tracker: $mask_stride"
  local deform_pose_flags=()
  if [[ "$DEFORM_FORCE_POSES" == "1" ]]; then
    deform_pose_flags+=(--force-poses)
  fi
  if [[ "$DEFORM_FORCE_SCALE" == "1" ]]; then
    deform_pose_flags+=(--force-scale)
  fi
  if [[ "$DEFORM_RENDER_VIDEO" == "1" ]]; then
    deform_pose_flags+=(--render-video)
  fi
  if [[ "$DEFORM_EXPORT_VIDEO_FRAMES_BOOL" == "1" ]]; then
    deform_pose_flags+=(--export-video-frames)
  fi

  local obj_name=""
  for obj_name in "${obj_names[@]}"; do
    [[ -z "$obj_name" ]] && continue

    local dargs=(
      --run-dir "$RUN_DIR"
      --mask-summary "$OUT/metadata/${NAME}_mask_summary.json"
      --object-name "$obj_name"
      --motion-output-root "$OUT/motion324_outputs"
      --manifest "$motion_manifest"
      --pose-mode "${DEFORM_POSE_MODE:-frame_track}"
      --frame-step 1
      --mask-stride "$mask_stride"
      "${deform_pose_flags[@]}"
      --blender-bin "$BLENDER_BIN"
      --blender-lib "$BLENDER_LIB"
    )
    if [[ -n "${OPG_SERVER_QUEUE:-}" ]]; then
      # SERVER_MODE:deform 走常驻 opg-server(FoundationPose/RoMaV2 已载)
      echo "[Step 8] deform 走常驻 opg-server (queue=$OPG_SERVER_QUEUE)"
      local argv_json
      argv_json="$(printf '%s\n' "${dargs[@]}" | "$OPG_PY" -c 'import json,sys; print(json.dumps([l.rstrip("\n") for l in sys.stdin]))')"
      "$OPG_PY" "$REPO/tools/model_server/client.py" --queue "$OPG_SERVER_QUEUE" --op deform \
        --args "{\"argv\": $argv_json}"
    else
      PYTHONPATH="$REPO/oneposeviagen/fpose:${PYTHONPATH:-}" \
      "$OPG_PY" @ENGINE_DIR@/tools/deform_pose_pipeline.py \
        "${dargs[@]}"
    fi

    if [[ "$DEFORM_LOCK_POSE_BOOL" == "1" ]]; then
      lock_deform_pose "$obj_name" "$DEFORM_LOCK_FRAME_INT"
      if [[ "$DEFORM_RENDER_VIDEO" == "1" ]]; then
        render_locked_deform_video "$obj_name"
      fi
    fi

    "$OPG_PY" @ENGINE_DIR@/tools/deform_apply_world_pose.py \
      --mesh-frames "$OUT/motion324_outputs/$NAME/$obj_name/mesh_frames" \
      --poses-world "$OUT/motion324_outputs/$NAME/$obj_name/poses_fp_world.json" \
      --scale 1.0 \
      --scale-json "$OUT/motion324_outputs/$NAME/$obj_name/scale.json" \
      --output-dir "$OUT/motion324_outputs/$NAME/$obj_name/world_mesh_frames"

    if [[ "$DEFORM_LOCK_POSE_BOOL" == "1" && "$DEFORM_LOCK_MESH_BOOL" == "1" ]]; then
      lock_deform_world_mesh_frames "$obj_name" "$DEFORM_LOCK_FRAME_INT"
    fi
  done
}

step9_deform_physics_sync() {
  echo "[Step 9] Deform physics sync"
  sync_pipeline_categories
  resolve_run_dir
  local cfg_effective
  cfg_effective="$(get_effective_config)"
  # Allow running step 9 directly: auto-create alignment if missing.
  ensure_alignment

  if [[ "$PHYSICS_ENABLE_BOOL" != "1" ]]; then
    echo "[Step 9] Physics disabled; skip deform physics sync."
    return
  fi

  local phys_flags=()
  if [[ "$PHYSICS_ALLOW_DOWN_BOOL" == "1" ]]; then
    phys_flags+=(--allow-down)
  fi
  if [[ "$PHYSICS_CONTACT_BOOL" == "1" ]]; then
    phys_flags+=(--contact-objects)
  fi

  "$OPG_PY" @ENGINE_DIR@/tools/physics_project_z_deform_seq.py \
    --run-dir "$RUN_DIR" \
    --config "$cfg_effective" \
    --alignment "$RUN_DIR/alignment_plane.json" \
    --motion-output-root "$OUT/motion324_outputs" \
    --video-name "$NAME" \
    --manifest "$OUT/motion324_outputs/$NAME/manifest.json" \
    --deform-frames-dir world_mesh_frames \
    --deform-output-frames-dir world_mesh_frames_physics \
    --rigid-pose-name poses_physics.json \
    --plane-z zero \
    --bottom-percent "$PHYSICS_BOTTOM_FLOAT" \
    --iters "$PHYSICS_ITERS_INT" \
    --max-drop "$PHYSICS_MAX_DROP_FLOAT" \
    "${phys_flags[@]}"
}

step10_export_scene_mesh() {
  echo "[Step 10] Export unified scene mesh frames"
  sync_pipeline_categories
  resolve_run_dir
  local cfg_effective
  cfg_effective="$(get_effective_config)"
  local mesh_args=(
    @ENGINE_DIR@/tools/export_scene_mesh_frames.py
    --run-dir "$RUN_DIR"
    --config "$cfg_effective"
    --output-dir "$RUN_DIR/scene_mesh_frames_all_world"
    --deform-root "$OUT/motion324_outputs"
    --deform-manifest "$OUT/motion324_outputs/$NAME/manifest.json"
    --alignment "$RUN_DIR/alignment_plane.json"
  )
  if [[ "$PHYSICS_ENABLE_BOOL" == "1" ]]; then
    mesh_args+=(--deform-frames-dir world_mesh_frames_physics --pose-name poses_physics.json)
  else
    mesh_args+=(--deform-frames-dir world_mesh_frames)
  fi
  "$OPG_PY" "${mesh_args[@]}"
}

ensure_alignment() {
  local cfg_effective
  cfg_effective="$(get_effective_config)"
  local plane_pcd
  plane_pcd="$(choose_plane_pcd)"
  local align="$RUN_DIR/alignment_plane.json"
  if [[ -f "$align" ]]; then
    local keep="0"
    keep="$(python3 - "$align" "$GRAVITY_SIGN_MODE" <<'PY'
import json, sys
path = sys.argv[1]
expected_mode = sys.argv[2].strip().lower()
try:
    data = json.load(open(path, "r", encoding="utf-8"))
except Exception:
    print("0")
    raise SystemExit
stats = data.get("stats", {})
mode = str(stats.get("gravity_sign_mode", "camera_up")).strip().lower()
camera_ok = int(stats.get("camera_up_prior", 0)) == 1
print("1" if mode == expected_mode and camera_ok else "0")
PY
)"
    if [[ "$keep" == "1" ]]; then
      return
    fi
    echo "[Info] Re-fitting alignment with camera-up prior: $align"
  fi
  "$OPG_PY" @ENGINE_DIR@/tools/fit_plane_align.py \
    --run-dir "$RUN_DIR" \
    --config "$cfg_effective" \
    --pcd "$plane_pcd" \
    --static-only \
    --num-planes "$PLANE_NUM_INT" \
    --bottom-percent "$PLANE_BOTTOM_FLOAT" \
    --gravity-sign-mode "$GRAVITY_SIGN_MODE" \
    --gravity-sign-samples "$GRAVITY_SIGN_SAMPLES_INT" \
    --camera-up-prior 1 \
    --camera-up-samples 5 \
    --out "$align"
}

step11_export_rigid_glb() {
  echo "[Step 11] Export static+rigid GLB"
  sync_pipeline_categories
  resolve_run_dir
  local cfg_effective
  cfg_effective="$(get_effective_config)"
  lock_static_poses "$RUN_DIR"
  ensure_alignment

  local glb_args=(
    @ENGINE_DIR@/tools/export_scene_glb_anim.py
    --run-dir "$RUN_DIR"
    --config "$cfg_effective"
    --output "$RUN_DIR/scene_anim_blender_aligned_plane_v3.glb"
    --coord blender_zup
    --alignment "$RUN_DIR/alignment_plane.json"
    --add-plane
    --plane-z static_minz
  )
  if [[ "$LOCK_STATIC_ENABLED_BOOL" == "1" ]]; then
    glb_args+=(--use-locked-static)
  fi
  "$OPG_PY" "${glb_args[@]}"
}

step12_export_rigid_physics_glb() {
  echo "[Step 12] Export static+rigid physics GLB"
  sync_pipeline_categories
  resolve_run_dir
  local cfg_effective
  cfg_effective="$(get_effective_config)"
  lock_static_poses "$RUN_DIR"
  ensure_alignment

  if [[ "$PHYSICS_ENABLE_BOOL" == "1" ]] && ! compgen -G "$RUN_DIR/objects/*/pose_result/poses_physics.json" >/dev/null; then
    echo "[Warn] poses_physics.json not found for some objects. Run step 7 first."
  fi

  local glb_args=(
    @ENGINE_DIR@/tools/export_scene_glb_anim.py
    --run-dir "$RUN_DIR"
    --config "$cfg_effective"
    --output "$RUN_DIR/scene_anim_blender_physics_projected_contact_v3_yup.glb"
    --coord blender_zup
    --alignment "$RUN_DIR/alignment_plane.json"
    --add-plane
    --plane-z zero
  )
  if [[ "$PHYSICS_ENABLE_BOOL" == "1" ]]; then
    glb_args+=(--pose-name poses_physics.json)
  fi
  if [[ "$LOCK_STATIC_ENABLED_BOOL" == "1" ]]; then
    glb_args+=(--use-locked-static)
  fi
  "$OPG_PY" "${glb_args[@]}"
}

step13_export_full_glb_prephysics() {
  echo "[Step 13] Export full-scene GLB pre-physics (with deform animation, no-plane, UV-seam-safe)"
  sync_pipeline_categories
  resolve_run_dir
  local cfg_effective
  cfg_effective="$(get_effective_config)"
  lock_static_poses "$RUN_DIR"
  ensure_alignment

  "$OPG_PY" @ENGINE_DIR@/tools/export_scene_glb_with_deform.py \
    --run-dir "$RUN_DIR" \
    --config "$cfg_effective" \
    --motion-output-root "$OUT/motion324_outputs" \
    --motion-manifest "$OUT/motion324_outputs/$NAME/manifest.json" \
    --deform-frames-dir world_mesh_frames \
    --output "$RUN_DIR/scene_anim_blender_aligned_plane_with_deform_prephysics.glb" \
    --no-plane \
    --coord blender_zup \
    --alignment "$RUN_DIR/alignment_plane.json" \
    --blender-bin "$BLENDER_BIN" \
    --blender-lib "$BLENDER_LIB"
}

step14_export_full_glb_physics() {
  echo "[Step 14] Export full-scene GLB physics (with deform animation, UV-seam-safe)"
  sync_pipeline_categories
  resolve_run_dir
  local cfg_effective
  cfg_effective="$(get_effective_config)"
  lock_static_poses "$RUN_DIR"
  ensure_alignment

  local export_args=(
    @ENGINE_DIR@/tools/export_scene_glb_with_deform.py
    --run-dir "$RUN_DIR"
    --config "$cfg_effective"
    --motion-output-root "$OUT/motion324_outputs"
    --motion-manifest "$OUT/motion324_outputs/$NAME/manifest.json"
    --output "$RUN_DIR/scene_anim_blender_physics_with_deform.glb"
    --coord blender_zup
    --alignment "$RUN_DIR/alignment_plane.json"
    --plane-z zero
    --blender-bin "$BLENDER_BIN"
    --blender-lib "$BLENDER_LIB"
  )
  if [[ "$PHYSICS_ENABLE_BOOL" == "1" ]]; then
    export_args+=(--deform-frames-dir world_mesh_frames_physics --pose-name poses_physics.json)
  else
    export_args+=(--deform-frames-dir world_mesh_frames)
  fi
  "$OPG_PY" "${export_args[@]}"
}

step15_generate_intrinsic_hdr_exr() {
  echo "[Step 15] Generate intrinsic HDR EXR from input video first frame"
  resolve_run_dir

  local video_input out_exr
  video_input="$RUN_DIR/${NAME}.mp4"
  if [[ ! -f "$video_input" ]]; then
    video_input="$VIDEO"
  fi
  [[ -f "$video_input" ]] || { echo "ERROR: input video not found for step 15: $video_input" >&2; exit 1; }
  [[ -f "$INTRHDR_RUNNER" ]] || { echo "ERROR: HDR runner not found: $INTRHDR_RUNNER" >&2; exit 1; }
  [[ -f "$INTRHDR_REPO/inference.py" ]] || { echo "ERROR: IntrinsicHDR repo missing inference.py: $INTRHDR_REPO" >&2; exit 1; }
  [[ -x "$HDR_PY" ]] || { echo "ERROR: HDR python not found: $HDR_PY" >&2; exit 1; }

  out_exr="$(default_step15_hdr_path)"
  mkdir -p "$(dirname "$out_exr")"
  bash "$INTRHDR_RUNNER" \
    --video "$video_input" \
    --output "$out_exr" \
    --project-dir "$INTRHDR_REPO" \
    --python "$HDR_PY"
}

find_flux_ref_image() {
  local run_dir="$1"
  local obj_name="$2"
  local preferred_mode="$3"
  "$OPG_PY" - "$run_dir" "$obj_name" "$preferred_mode" <<'PY'
import json
import pathlib
import sys

run_dir = pathlib.Path(sys.argv[1]).resolve()
obj_name = sys.argv[2].strip()
preferred_mode = sys.argv[3].strip().lower()

root = run_dir / "objects" / "fluxoutput" / obj_name
if not root.is_dir():
    raise SystemExit(f"ERROR: flux output dir not found: {root}")

mode_dirs = [p for p in root.iterdir() if p.is_dir()]
if not mode_dirs:
    raise SystemExit(f"ERROR: no mode directories in flux output: {root}")

ordered = []
if preferred_mode:
    pref = root / preferred_mode
    if pref.is_dir():
        ordered.append(pref)
for p in sorted(mode_dirs):
    if p not in ordered:
        ordered.append(p)

candidates = []

def add_candidate(path: pathlib.Path):
    if path.is_file():
        candidates.append((path.stat().st_mtime, path))

for mode_dir in ordered:
    latest_json = mode_dir / "latest.json"
    if latest_json.is_file():
        try:
            payload = json.loads(latest_json.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
        final_output = str(payload.get("final_output", "")).strip()
        if final_output:
            add_candidate(pathlib.Path(final_output))

if not candidates:
    for mode_dir in ordered:
        for run_info in mode_dir.glob("*/run_info.json"):
            try:
                payload = json.loads(run_info.read_text(encoding="utf-8"))
            except Exception:
                continue
            final_output = str(payload.get("final_output", "")).strip()
            if final_output:
                add_candidate(pathlib.Path(final_output))

if not candidates:
    for mode_dir in ordered:
        for png in mode_dir.glob("*/*_seed*.png"):
            add_candidate(png)

if not candidates:
    raise SystemExit(
        f"ERROR: no flux reference image found for object '{obj_name}' under {root}"
    )

candidates.sort(key=lambda t: t[0])
print(str(candidates[-1][1].resolve()))
PY
}

step16_rerun_failed_step6_objects() {
  echo "[Step 16] Rerun failed step-6 objects + refresh point clouds"
  sync_pipeline_categories
  resolve_run_dir

  local cfg_main="$OUT/recon_ready/$NAME/pipeline_config.json"
  local cfg_effective="$OUT/recon_ready/$NAME/pipeline_config_effective.json"
  local err_json="$RUN_DIR/object_errors_step6.json"
  local rerun_ref_map_effective="$RERUN_REF_MAP"
  local rerun_ref_image_effective="$RERUN_REF_IMAGE"
  if [[ "$RERUN_USE_FLUX_REF_BOOL" == "1" ]]; then
    local flux_ref_pairs=()
    local obj_name=""
    local obj_ref_image=""
    while IFS= read -r obj_name; do
      [[ -z "$obj_name" ]] && continue
      obj_ref_image="$(find_flux_ref_image "$RUN_DIR" "$obj_name" "$FLUX_MODE_CANONICAL")"
      if [[ -z "$obj_ref_image" || ! -f "$obj_ref_image" ]]; then
        echo "ERROR: failed to resolve flux ref image for '$obj_name'." >&2
        exit 1
      fi
      echo "[Step 16] use flux ref image [$obj_name]: $obj_ref_image"
      flux_ref_pairs+=("$obj_name" "$obj_ref_image")
    done < <(parse_csv_items "$RERUN_OBJECTS")
    if [[ "${#flux_ref_pairs[@]}" -le 0 ]]; then
      echo "ERROR: --flux found no valid objects in --rerun-objects." >&2
      exit 1
    fi

    local ref_map_json="$RUN_DIR/.step16_ref_map_flux.json"
    "$OPG_PY" - "$ref_map_json" "${flux_ref_pairs[@]}" <<'PY'
import json
import pathlib
import sys

out = pathlib.Path(sys.argv[1]).resolve()
args = sys.argv[2:]
if not args or len(args) % 2 != 0:
    raise SystemExit("ERROR: internal error building flux ref-map (invalid arg pairs)")

payload = {}
for i in range(0, len(args), 2):
    obj = args[i].strip()
    img = pathlib.Path(args[i + 1]).resolve()
    payload[obj] = {"ref_image": str(img)}

out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"[Step 16] generated ref-map: {out}")
PY
    rerun_ref_map_effective="$ref_map_json"
    rerun_ref_image_effective=""
  fi

  if [[ -n "$rerun_ref_image_effective" ]]; then
    local obj_name="$RERUN_SINGLE_OBJECT"
    if [[ -z "$obj_name" ]]; then
      obj_name="$(extract_single_csv_item "$RERUN_OBJECTS")"
    fi
    local ref_map_json="$RUN_DIR/.step16_ref_map_${obj_name}.json"
    "$OPG_PY" - "$ref_map_json" "$obj_name" "$rerun_ref_image_effective" <<'PY'
import json
import pathlib
import sys

out = pathlib.Path(sys.argv[1]).resolve()
obj = sys.argv[2]
img = str(pathlib.Path(sys.argv[3]).resolve())
payload = {obj: {"ref_image": img}}
out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"[Step 16] generated ref-map: {out}")
PY
    rerun_ref_map_effective="$ref_map_json"
  fi

  local rerun_args=(
    @ENGINE_DIR@/tools/rerun_step6_objects.py
    --run-dir "$RUN_DIR"
    --config "$cfg_main"
    --error-report "$err_json"
    --output-effective-config "$cfg_effective"
  )
  if [[ "$RERUN_ANCHOR_FRAME_INT" -ge 0 ]]; then
    rerun_args+=(--anchor-frame "$RERUN_ANCHOR_FRAME_INT")
  fi
  if [[ -n "$rerun_ref_map_effective" ]]; then
    rerun_args+=(--ref-map "$rerun_ref_map_effective")
  fi
  if [[ -n "$RERUN_OBJECTS" ]]; then
    rerun_args+=(--objects "$RERUN_OBJECTS" --only-failed 0)
  else
    rerun_args+=(--only-failed "$RERUN_ONLY_FAILED_BOOL")
  fi

  "$OPG_PY" "${rerun_args[@]}"
  if [[ -f "$cfg_effective" ]]; then
    state_set effective_config "$cfg_effective"
  fi
  if [[ -f "$err_json" ]]; then
    state_set step6_error_report "$err_json"
  fi
}

step17_render_fullscene_deform_white_split_video() {
  echo "[Step 17] Render full-scene + deform white-model split video"
  sync_pipeline_categories
  resolve_run_dir
  lock_static_poses "$RUN_DIR"
  ensure_alignment

  local cfg_effective
  cfg_effective="$(get_effective_config)"
  local result_npz="$RUN_DIR/results/result.npz"
  if [[ ! -f "$result_npz" ]]; then
    echo "ERROR: missing $result_npz" >&2
    exit 1
  fi
  if [[ ! -x "$BLENDER_BIN" ]]; then
    echo "ERROR: Blender not found: $BLENDER_BIN" >&2
    exit 1
  fi

  local motion_manifest="$OUT/motion324_outputs/$NAME/manifest.json"

  local mesh_dir="$RUN_DIR/scene_mesh_frames_all_world_deform_noalign"
  local render_video="$RUN_DIR/fullscene_deform_objseq_white_clay_camview.mp4"
  local split_video="$RUN_DIR/fullscene_deform_objseq_white_left_rgb_right_split10_h264.mp4"
  local split_alias="$RUN_DIR/fullscene_deform_objseq_white_clay_split10_h264.mp4"
  local rgb_video="$RUN_DIR/${NAME}.mp4"
  if [[ ! -f "$rgb_video" ]]; then
    rgb_video="$VIDEO"
  fi
  if [[ ! -f "$rgb_video" ]]; then
    echo "ERROR: RGB video not found in RUN_DIR or --video path." >&2
    exit 1
  fi

  local num_frames
  num_frames="$("$OPG_PY" - "$result_npz" <<'PY'
import numpy as np
import sys
d = np.load(sys.argv[1])
print(int(d["extrinsics"].shape[0]))
PY
)"
  if [[ -z "$num_frames" || "$num_frames" -le 0 ]]; then
    echo "ERROR: invalid frame count from $result_npz" >&2
    exit 1
  fi

  local tracker_stride
  tracker_stride="$(get_tracker_sample_stride)"
  if [[ -z "$tracker_stride" || "$tracker_stride" -le 0 ]]; then
    tracker_stride=1
  fi
  local rgb_select_info rgb_select_expr rgb_selected_frames rgb_src_frames rgb_first_idx rgb_last_idx
  rgb_select_info="$(compute_rgb_select_expr "$rgb_video" "$num_frames" "$tracker_stride")"
  rgb_select_expr="$(printf '%s\n' "$rgb_select_info" | sed -n '1p')"
  rgb_selected_frames="$(printf '%s\n' "$rgb_select_info" | sed -n '2p')"
  rgb_src_frames="$(printf '%s\n' "$rgb_select_info" | sed -n '3p')"
  rgb_first_idx="$(printf '%s\n' "$rgb_select_info" | sed -n '4p')"
  rgb_last_idx="$(printf '%s\n' "$rgb_select_info" | sed -n '5p')"
  if [[ -z "$rgb_select_expr" ]]; then
    rgb_select_expr="not(mod(n,1))"
  fi
  if [[ -z "$rgb_selected_frames" ]]; then
    rgb_selected_frames=0
  fi
  if [[ -z "$rgb_src_frames" ]]; then
    rgb_src_frames=0
  fi
  echo "[Step 17] RGB frame mapping for split compose: stride=${tracker_stride}, src=${rgb_src_frames}, target=${num_frames}, picked=${rgb_selected_frames}, first_idx=${rgb_first_idx:-0}, last_idx=${rgb_last_idx:-0}"

  # Keep frame meshes in CV world (no alignment applied here), then apply alignment only at render camera stage.
  local mesh_export_args=(
    @ENGINE_DIR@/tools/export_scene_mesh_frames.py
    --run-dir "$RUN_DIR"
    --config "$cfg_effective"
    --output-dir "$mesh_dir"
    --max-frames "$num_frames"
  )
  if [[ "$LOCK_STATIC_ENABLED_BOOL" == "1" ]]; then
    mesh_export_args+=(--use-locked-static)
  fi
  if [[ -f "$motion_manifest" ]]; then
    mesh_export_args+=(
      --deform-root "$OUT/motion324_outputs"
      --deform-manifest "$motion_manifest"
      --deform-frames-dir world_mesh_frames
    )
  else
    echo "[Warn] motion manifest missing, render rigid/static scene only: $motion_manifest"
  fi
  "$OPG_PY" "${mesh_export_args[@]}"
  local mesh_frame_count
  mesh_frame_count="$(find "$mesh_dir" -maxdepth 1 -type f -name 'frame_*.obj' | wc -l | tr -d ' ')"
  if [[ -z "$mesh_frame_count" || "$mesh_frame_count" -eq 0 ]]; then
    echo "[Step 17] No frame_*.obj mesh frames exported; skip white-model render."
    return
  fi

  LD_LIBRARY_PATH="$BLENDER_LIB:${LD_LIBRARY_PATH:-}" "$BLENDER_BIN" -b \
    -P @ENGINE_DIR@/tools/blender_render_obj_sequence_with_video_camera.py -- \
    --mesh-dir "$mesh_dir" \
    --result-npz "$result_npz" \
    --output-video "$render_video" \
    --alignment "$RUN_DIR/alignment_plane.json" \
    --coord blender_zup \
    --camera-axis standard \
    --world-conv identity \
    --white-clay \
    --bg-gray 0.35 \
    --world-strength 1.0 \
    --sun-energy 2.5 \
    --camera-headlight \
    --camera-headlight-type sun \
    --camera-headlight-energy 8 \
    --fps 10

  local ffmpeg_bin
  ffmpeg_bin="$("$OPG_PY" - <<'PY'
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
  if [[ -z "$ffmpeg_bin" || ! -x "$ffmpeg_bin" ]]; then
    echo "ERROR: ffmpeg not found. Install ffmpeg or imageio-ffmpeg in opg env." >&2
    exit 1
  fi

  "$ffmpeg_bin" -y \
    -i "$render_video" \
    -i "$rgb_video" \
    -filter_complex \
    "[0:v]fps=10,scale=1008:560[wm];[1:v]select='${rgb_select_expr}',setpts=N/(10*TB),scale=1008:560[rgb];[wm]crop=504:560:0:0[wm_l];[rgb]crop=504:560:504:0[rgb_r];[wm_l][rgb_r]hstack=inputs=2[mix];[mix]drawbox=x=503:y=0:w=2:h=560:color=white@1:t=fill[out]" \
    -map "[out]" \
    -an \
    -r 10 \
    -c:v libx264 \
    -pix_fmt yuv420p \
    -crf 18 \
    -preset fast \
    -frames:v "$num_frames" \
    "$split_video"

  cp -f "$split_video" "$split_alias"
  state_set step17_white_camview_video "$render_video"
  state_set step17_white_split_video "$split_video"
  echo "[OK] White camview video: $render_video"
  echo "[OK] Left-white/right-rgb split video: $split_video"
}

step18_render_fullscene_deform_textured_split_video() {
  echo "[Step 18] Render full-scene + deform textured split video"
  sync_pipeline_categories
  resolve_run_dir
  lock_static_poses "$RUN_DIR"
  ensure_alignment

  local cfg_effective hdr_path
  cfg_effective="$(get_effective_config)"
  local result_npz="$RUN_DIR/results/result.npz"
  if [[ ! -f "$result_npz" ]]; then
    echo "ERROR: missing $result_npz" >&2
    exit 1
  fi
  if [[ ! -x "$BLENDER_BIN" ]]; then
    echo "ERROR: Blender not found: $BLENDER_BIN" >&2
    exit 1
  fi

  local motion_manifest="$OUT/motion324_outputs/$NAME/manifest.json"
  hdr_path="$(resolve_step18_hdr_path)"

  local render_video_tex="$RUN_DIR/fullscene_deform_objseq_textured_camview.mp4"
  local split_video_tex="$RUN_DIR/fullscene_deform_objseq_textured_left_rgb_right_split10_h264.mp4"
  local split_alias_tex="$RUN_DIR/fullscene_deform_objseq_textured_split10_h264.mp4"
  local render_video_tex_compat="$RUN_DIR/fullscene_deform_textured_camview.mp4"
  local split_video_tex_compat="$RUN_DIR/fullscene_deform_textured_left_rgb_right_split10_h264.mp4"
  local split_alias_tex_compat="$RUN_DIR/fullscene_deform_textured_split10_h264.mp4"
  local rgb_video="$RUN_DIR/${NAME}.mp4"
  if [[ ! -f "$rgb_video" ]]; then
    rgb_video="$VIDEO"
  fi
  if [[ ! -f "$rgb_video" ]]; then
    echo "ERROR: RGB video not found in RUN_DIR or --video path." >&2
    exit 1
  fi

  local num_frames
  num_frames="$("$OPG_PY" - "$result_npz" <<'PY'
import numpy as np
import sys
d = np.load(sys.argv[1])
print(int(d["extrinsics"].shape[0]))
PY
)"
  if [[ -z "$num_frames" || "$num_frames" -le 0 ]]; then
    echo "ERROR: invalid frame count from $result_npz" >&2
    exit 1
  fi

  local tracker_stride
  tracker_stride="$(get_tracker_sample_stride)"
  if [[ -z "$tracker_stride" || "$tracker_stride" -le 0 ]]; then
    tracker_stride=1
  fi
  local rgb_select_info rgb_select_expr rgb_selected_frames rgb_src_frames rgb_first_idx rgb_last_idx
  rgb_select_info="$(compute_rgb_select_expr "$rgb_video" "$num_frames" "$tracker_stride")"
  rgb_select_expr="$(printf '%s\n' "$rgb_select_info" | sed -n '1p')"
  rgb_selected_frames="$(printf '%s\n' "$rgb_select_info" | sed -n '2p')"
  rgb_src_frames="$(printf '%s\n' "$rgb_select_info" | sed -n '3p')"
  rgb_first_idx="$(printf '%s\n' "$rgb_select_info" | sed -n '4p')"
  rgb_last_idx="$(printf '%s\n' "$rgb_select_info" | sed -n '5p')"
  if [[ -z "$rgb_select_expr" ]]; then
    rgb_select_expr="not(mod(n,1))"
  fi
  if [[ -z "$rgb_selected_frames" ]]; then
    rgb_selected_frames=0
  fi
  if [[ -z "$rgb_src_frames" ]]; then
    rgb_src_frames=0
  fi
  echo "[Step 18] RGB frame mapping for split compose: stride=${tracker_stride}, src=${rgb_src_frames}, target=${num_frames}, picked=${rgb_selected_frames}, first_idx=${rgb_first_idx:-0}, last_idx=${rgb_last_idx:-0}"

  local step18_deform_frames_dir="$STEP18_DEFORM_FRAMES_DIR"
  if [[ "$PHYSICS_ENABLE_BOOL" != "1" ]]; then
    step18_deform_frames_dir="world_mesh_frames"
    echo "[Step 18] Physics disabled; render original rigid poses and deform meshes."
  elif [[ "$DEFORM_LOCK_POSE_BOOL" == "1" && "$STEP18_DEFORM_FRAMES_DIR_EXPLICIT" != "1" ]]; then
    step18_deform_frames_dir="world_mesh_frames"
    echo "[Step 18] DEFORM_LOCK_POSE=1 detected; defaulting deform frames to ${step18_deform_frames_dir} to preserve lock."
  fi

  # Keep step-17-like layout path: render per-object/per-frame with textures directly.
  local step18_render_args=(
    --run-dir "$RUN_DIR"
    --config "$cfg_effective"
    --result-npz "$result_npz"
    --output-video "$render_video_tex"
    --alignment "$RUN_DIR/alignment_plane.json"
    --coord blender_zup
    --camera-axis standard
    --world-conv identity
    --deform-root "$OUT/motion324_outputs"
    --deform-manifest "$motion_manifest"
    --deform-frames-dir "$step18_deform_frames_dir"
    --bg-gray 1.0
    --world-strength 1.0
    --sun-energy 2.5
    --camera-headlight
    --camera-headlight-type sun
    --camera-headlight-energy 8
    --dark-texture-fallback-ref
    --dark-texture-thresh 40
    --dark-texture-target-p99 110
    --dark-texture-max-gain 8  #暗物体亮度增益
    --fps 10
    --max-frames "$num_frames"
  )
  if [[ "$PHYSICS_ENABLE_BOOL" == "1" ]]; then
    step18_render_args+=(--pose-name poses_physics.json --add-plane --plane-scale 1.35 --plane-gray 0.72)
  fi
  if [[ "$LOCK_STATIC_ENABLED_BOOL" == "1" ]]; then
    step18_render_args+=(--use-locked-static)
  fi
  if [[ -n "$hdr_path" ]]; then
    step18_render_args+=(--hdr "$hdr_path")
  fi
  if [[ "$STEP18_UNLIT_TEXTURE_BOOL" == "1" ]]; then
    step18_render_args+=(--unlit-texture --unlit-emission-strength 1.0)
  fi
  LD_LIBRARY_PATH="$BLENDER_LIB:${LD_LIBRARY_PATH:-}" "$BLENDER_BIN" -b \
    -P @ENGINE_DIR@/tools/blender_render_scene_textured_with_video_camera.py -- \
    "${step18_render_args[@]}"

  local ffmpeg_bin
  ffmpeg_bin="$("$OPG_PY" - <<'PY'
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
  if [[ -z "$ffmpeg_bin" || ! -x "$ffmpeg_bin" ]]; then
    echo "ERROR: ffmpeg not found. Install ffmpeg or imageio-ffmpeg in opg env." >&2
    exit 1
  fi

  "$ffmpeg_bin" -y \
    -i "$render_video_tex" \
    -i "$rgb_video" \
    -filter_complex \
    "[0:v]fps=10,scale=1008:560[tex];[1:v]select='${rgb_select_expr}',setpts=N/(10*TB),scale=1008:560[rgb];[tex]crop=504:560:0:0[tex_l];[rgb]crop=504:560:504:0[rgb_r];[tex_l][rgb_r]hstack=inputs=2[mix];[mix]drawbox=x=503:y=0:w=2:h=560:color=white@1:t=fill[out]" \
    -map "[out]" \
    -an \
    -r 10 \
    -c:v libx264 \
    -pix_fmt yuv420p \
    -crf 18 \
    -preset fast \
    -frames:v "$num_frames" \
    "$split_video_tex"

  cp -f "$split_video_tex" "$split_alias_tex"
  cp -f "$render_video_tex" "$render_video_tex_compat"
  cp -f "$split_video_tex" "$split_video_tex_compat"
  cp -f "$split_video_tex" "$split_alias_tex_compat"
  state_set step18_textured_camview_video "$render_video_tex"
  state_set step18_textured_split_video "$split_video_tex"
  echo "[OK] Textured camview video: $render_video_tex"
  echo "[OK] Left-textured/right-rgb split video: $split_video_tex"
}

step19_flux2_single_ref_edit() {
  echo "[Step 19] FLUX.2 single-reference object edit"
  resolve_run_dir

  if [[ -z "$FLUX_OBJ_NAME" ]]; then
    echo "ERROR: --flux-obj-name is required for step 19." >&2
    exit 1
  fi
  if [[ ! -x "$FLUX_PY" ]]; then
    echo "ERROR: flux python not found/executable: $FLUX_PY" >&2
    exit 1
  fi
  if [[ ! -f "$FLUX_STEP19_SCRIPT" ]]; then
    echo "ERROR: step-19 helper script not found: $FLUX_STEP19_SCRIPT" >&2
    exit 1
  fi
  if [[ ! -d "$FLUX2_REPO" ]]; then
    echo "ERROR: flux2 repo not found: $FLUX2_REPO" >&2
    exit 1
  fi

  local model_path="@CKPTS@/flux2/flux-2-klein-9b.safetensors"
  local ae_path="@CKPTS@/flux2/ae.safetensors"
  local qwen_model_path="@CKPTS@/flux2/text_encoder"
  local qwen_tokenizer_path="@CKPTS@/flux2/tokenizer"

  if [[ ! -f "$model_path" ]]; then
    echo "ERROR: missing FLUX model file: $model_path" >&2
    exit 1
  fi
  if [[ ! -f "$ae_path" ]]; then
    echo "ERROR: missing AE model file: $ae_path" >&2
    exit 1
  fi
  if [[ ! -d "$qwen_model_path" ]]; then
    echo "ERROR: missing Qwen text encoder dir: $qwen_model_path" >&2
    exit 1
  fi
  if [[ ! -d "$qwen_tokenizer_path" ]]; then
    echo "ERROR: missing Qwen tokenizer dir: $qwen_tokenizer_path" >&2
    exit 1
  fi

  local py_path="$FLUX2_REPO/src"
  local flux_objects=()
  local obj_name=""
  while IFS= read -r obj_name; do
    [[ -n "$obj_name" ]] && flux_objects+=("$obj_name")
  done < <(parse_csv_items "$FLUX_OBJ_NAME")

  local succeeded=()
  local failed=()
  local out_roots=()

  for obj_name in "${flux_objects[@]}"; do
    local cmd=(
      "$FLUX_PY"
      "$FLUX_STEP19_SCRIPT"
      --run-dir "$RUN_DIR"
      --obj-name "$obj_name"
      --mode "$FLUX_MODE_CANONICAL"
      --seed "$FLUX_SEED_INT"
      --out-width "$FLUX_OUT_WIDTH_INT"
      --out-height "$FLUX_OUT_HEIGHT_INT"
      --match-image-size "$FLUX_MATCH_IMAGE_SIZE_CANONICAL"
      --use-rgb-crop-ref "$FLUX_USE_RGB_CROP_REF_BOOL"
      --flux-python "$FLUX_PY"
      --flux-repo "$FLUX2_REPO"
      --model-name flux.2-klein-9b
    )
    if [[ -n "$FLUX_PROMPT_AMODAL" ]]; then
      cmd+=(--prompt-amodal "$FLUX_PROMPT_AMODAL")
    fi
    if [[ -n "$FLUX_PROMPT_VIEW" ]]; then
      cmd+=(--prompt-view "$FLUX_PROMPT_VIEW")
    fi

    echo "[Step 19] object: $obj_name"
    if [[ -n "$FLUX_GPU" ]]; then
      if ! CUDA_VISIBLE_DEVICES="$FLUX_GPU" \
        PYTHONPATH="$py_path:${PYTHONPATH:-}" \
        KLEIN_9B_MODEL_PATH="$model_path" \
        AE_MODEL_PATH="$ae_path" \
        QWEN3_8B_MODEL_PATH="$qwen_model_path" \
        QWEN3_8B_TOKENIZER_PATH="$qwen_tokenizer_path" \
        FLUX2_ENABLE_AUX_MODEL=0 \
        "${cmd[@]}"; then
        failed+=("$obj_name")
        continue
      fi
    else
      if ! PYTHONPATH="$py_path:${PYTHONPATH:-}" \
        KLEIN_9B_MODEL_PATH="$model_path" \
        AE_MODEL_PATH="$ae_path" \
        QWEN3_8B_MODEL_PATH="$qwen_model_path" \
        QWEN3_8B_TOKENIZER_PATH="$qwen_tokenizer_path" \
        FLUX2_ENABLE_AUX_MODEL=0 \
        "${cmd[@]}"; then
        failed+=("$obj_name")
        continue
      fi
    fi

    succeeded+=("$obj_name")
    local out_root="$RUN_DIR/objects/fluxoutput/$obj_name/$FLUX_MODE_CANONICAL"
    out_roots+=("$out_root")
    echo "[OK] Step 19 output root [$obj_name]: $out_root"
  done

  if [[ "${#failed[@]}" -gt 0 ]]; then
    echo "ERROR: step 19 failed objects: $(IFS=,; echo "${failed[*]}")" >&2
    exit 1
  fi

  local step19_out_root="$RUN_DIR/objects/fluxoutput"
  if [[ "${#out_roots[@]}" -eq 1 ]]; then
    step19_out_root="${out_roots[0]}"
  fi
  state_set step19_flux_obj "$FLUX_OBJ_NAME"
  state_set step19_flux_mode "$FLUX_MODE_CANONICAL"
  state_set step19_flux_output_root "$step19_out_root"
  if [[ "${#out_roots[@]}" -gt 0 ]]; then
    state_set step19_flux_output_roots "$(IFS=,; echo "${out_roots[*]}")"
  fi
  echo "[OK] Step 19 completed objects: $(IFS=,; echo "${succeeded[*]}")"
  echo "[OK] Step 19 output root: $step19_out_root"
}

step20_render_fullscene_white_textured_split_video() {
  echo "[Step 20] Render mixed split video (left white / right textured)"
  sync_pipeline_categories
  resolve_run_dir
  ensure_alignment

  local result_npz="$RUN_DIR/results/result.npz"
  if [[ ! -f "$result_npz" ]]; then
    echo "ERROR: missing $result_npz" >&2
    exit 1
  fi

  local white_camview="$RUN_DIR/fullscene_deform_objseq_white_clay_camview.mp4"
  local textured_camview="$RUN_DIR/fullscene_deform_objseq_textured_camview.mp4"
  if [[ ! -f "$white_camview" ]]; then
    echo "ERROR: missing step-17 white camview video: $white_camview (run step 17 first)." >&2
    exit 1
  fi
  if [[ ! -f "$textured_camview" ]]; then
    echo "ERROR: missing step-18 textured camview video: $textured_camview (run step 18 first)." >&2
    exit 1
  fi

  local split_video="$RUN_DIR/splitteaser.mp4"
  local split_alias="$RUN_DIR/fullscene_deform_objseq_white_textured_split10_h264.mp4"

  local num_frames
  num_frames="$("$OPG_PY" - "$result_npz" <<'PY'
import numpy as np
import sys
d = np.load(sys.argv[1])
print(int(d["extrinsics"].shape[0]))
PY
)"
  if [[ -z "$num_frames" || "$num_frames" -le 0 ]]; then
    echo "ERROR: invalid frame count from $result_npz" >&2
    exit 1
  fi

  local ffmpeg_bin
  ffmpeg_bin="$("$OPG_PY" - <<'PY'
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
  if [[ -z "$ffmpeg_bin" || ! -x "$ffmpeg_bin" ]]; then
    echo "ERROR: ffmpeg not found. Install ffmpeg or imageio-ffmpeg in opg env." >&2
    exit 1
  fi

  "$ffmpeg_bin" -y \
    -i "$white_camview" \
    -i "$textured_camview" \
    -filter_complex \
    "[0:v]fps=10,scale=1008:560[white];[1:v]fps=10,scale=1008:560[tex];[white]crop=504:560:0:0[white_l];[tex]crop=504:560:504:0[tex_r];[white_l][tex_r]hstack=inputs=2[mix];[mix]drawbox=x=503:y=0:w=2:h=560:color=white@1:t=fill[out]" \
    -map "[out]" \
    -an \
    -r 10 \
    -c:v libx264 \
    -pix_fmt yuv420p \
    -crf 18 \
    -preset fast \
    -frames:v "$num_frames" \
    "$split_video"

  cp -f "$split_video" "$split_alias"
  state_set step20_white_textured_split_video "$split_video"
  echo "[OK] Step 20 mixed split video: $split_video"
}

step21_split_video_to_frames() {
  echo "[Step 21] Split video into frames"
  local input_video="$VIDEO"
  if [[ ! -f "$input_video" ]]; then
    echo "ERROR: step 21 input video not found: $input_video" >&2
    exit 1
  fi

  local video_name video_stem video_dir frames_dir
  video_name="$(basename "$input_video")"
  video_stem="${video_name%.*}"
  video_dir="$(dirname "$input_video")"
  frames_dir="${video_dir}/${video_stem}_frames"
  mkdir -p "$frames_dir"

  local frame_info
  frame_info="$("$OPG_PY" - "$input_video" "$frames_dir" <<'PY'
import sys
from pathlib import Path

try:
    import cv2  # type: ignore
except Exception as exc:
    raise RuntimeError("OpenCV (cv2) is required in OPG_PY env for step 21.") from exc

video_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

# Avoid stale files when re-running on the same output dir.
for p in out_dir.glob("[0-9][0-9][0-9][0-9][0-9][0-9].png"):
    p.unlink()

cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {video_path}")

fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

count = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    out_path = out_dir / f"{count:06d}.png"
    if not cv2.imwrite(str(out_path), frame):
        raise RuntimeError(f"Failed to write frame: {out_path}")
    count += 1
cap.release()

print(f"FRAME_COUNT={count}")
print(f"FPS={fps}")
print(f"WIDTH={width}")
print(f"HEIGHT={height}")
PY
)"

  local frame_count="" fps="" width="" height=""
  while IFS='=' read -r key value; do
    case "$key" in
      FRAME_COUNT) frame_count="$value" ;;
      FPS) fps="$value" ;;
      WIDTH) width="$value" ;;
      HEIGHT) height="$value" ;;
    esac
  done <<<"$frame_info"

  state_set step21_input_video "$input_video"
  state_set step21_frames_dir "$frames_dir"
  state_set step21_frame_count "${frame_count:-0}"
  if [[ -n "$fps" ]]; then
    state_set step21_video_fps "$fps"
  fi
  if [[ -n "$width" && -n "$height" ]]; then
    state_set step21_video_size "${width}x${height}"
  fi

  echo "[OK] Step 21 input video: $input_video"
  echo "[OK] Step 21 frames dir: $frames_dir"
  echo "[OK] Step 21 frame count: ${frame_count:-0}"
  if [[ -n "$fps" ]]; then
    echo "[OK] Step 21 source FPS: $fps"
  fi
  if [[ -n "$width" && -n "$height" ]]; then
    echo "[OK] Step 21 source size: ${width}x${height}"
  fi
}

run_step() {
  case "$1" in
    1) step1_labels ;;
    1.4) step1_4_add_labels ;;
    1.5) step1_5_prune_labels ;;
    2) step2_masks ;;
    2.5) step2_5_merge_mask_labels ;;
    3) step3_build_motion_inputs ;;
    4) step4_run_motion324 ;;
    5) step5_scan_motion_outputs ;;
    6) step6_reconstruct_rigid ;;
    7) step7_plane_and_rigid_physics ;;
    8) step8_deform_world_mesh ;;
    9) step9_deform_physics_sync ;;
    10) step10_export_scene_mesh ;;
    11) step11_export_rigid_glb ;;
    12) step12_export_rigid_physics_glb ;;
    13) step13_export_full_glb_prephysics ;;
    14) step14_export_full_glb_physics ;;
    15) step15_generate_intrinsic_hdr_exr ;;
    16) step16_rerun_failed_step6_objects ;;
    17) step17_render_fullscene_deform_white_split_video ;;
    18) step18_render_fullscene_deform_textured_split_video ;;
    19) step19_flux2_single_ref_edit ;;
    20) step20_render_fullscene_white_textured_split_video ;;
    21) step21_split_video_to_frames ;;
    *)
      echo "ERROR: unknown step '$1'" >&2
      exit 1
      ;;
  esac
}

echo "[Config] VIDEO=$VIDEO"
echo "[Config] NAME=$NAME"
echo "[Config] OUT_BASE=$OUT_BASE"
echo "[Config] OUT=$OUT"
echo "[Config] WORKSPACE_KEY=$WORKSPACE_KEY"
if [[ -n "$WORKSPACE_POINTER_FILE" ]]; then
  echo "[Config] WORKSPACE_POINTER=$WORKSPACE_POINTER_FILE"
fi
echo "[Config] LOCK_STATIC_MODE=$LOCK_STATIC_MODE_CANONICAL"
echo "[Config] DEFORM_LOCK_POSE=$DEFORM_LOCK_POSE_BOOL"
echo "[Config] DEFORM_LOCK_FRAME=$DEFORM_LOCK_FRAME_INT"
echo "[Config] DEFORM_LOCK_MESH=$DEFORM_LOCK_MESH_BOOL"
echo "[Config] DEFORM_EXPORT_VIDEO_FRAMES=$DEFORM_EXPORT_VIDEO_FRAMES_BOOL"
echo "[Config] PHYSICS_ENABLE=$PHYSICS_ENABLE_BOOL"
echo "[Config] PLANE_NUM=$PLANE_NUM_INT"
echo "[Config] PLANE_BOTTOM=$PLANE_BOTTOM_FLOAT"
echo "[Config] PHYSICS_BOTTOM=$PHYSICS_BOTTOM_FLOAT"
echo "[Config] PHYSICS_ITERS=$PHYSICS_ITERS_INT"
echo "[Config] PHYSICS_MAX_DROP=$PHYSICS_MAX_DROP_FLOAT"
echo "[Config] PHYSICS_ALLOW_DOWN=$PHYSICS_ALLOW_DOWN_BOOL"
echo "[Config] PHYSICS_CONTACT=$PHYSICS_CONTACT_BOOL"
echo "[Config] STEP18_DEFORM_FRAMES_DIR=$STEP18_DEFORM_FRAMES_DIR"
echo "[Config] MOTION_NORMALIZE_ZOOM=$MOTION_NORMALIZE_ZOOM_BOOL"
echo "[Config] STEP18_UNLIT_TEXTURE=$STEP18_UNLIT_TEXTURE_BOOL"
if [[ "$MOTION_NORMALIZE_ZOOM_BOOL" == "1" ]]; then
  echo "[Config] MOTION_NORMALIZE_TARGET_RATIO=$MOTION_NORMALIZE_TARGET_RATIO"
  echo "[Config] MOTION_NORMALIZE_SMOOTH=$MOTION_NORMALIZE_SMOOTH"
  echo "[Config] MOTION_NORMALIZE_OUT_SIZE=$MOTION_NORMALIZE_OUT_SIZE"
fi
echo "[Config] QWEN_BACKEND=$QWEN_BACKEND"
echo "[Config] CONTINUE_ON_ERROR=$CONTINUE_ON_ERROR_BOOL"
echo "[Config] RERUN_ONLY_FAILED=$RERUN_ONLY_FAILED_BOOL"
echo "[Config] RERUN_ANCHOR_FRAME=$RERUN_ANCHOR_FRAME_INT"
echo "[Config] RERUN_USE_FLUX_REF=$RERUN_USE_FLUX_REF_BOOL"
if [[ -n "$RERUN_OBJECTS" ]]; then
  echo "[Config] RERUN_OBJECTS=$RERUN_OBJECTS"
fi
if [[ -n "$RERUN_REF_MAP" ]]; then
  echo "[Config] RERUN_REF_MAP=$RERUN_REF_MAP"
fi
if [[ -n "$RERUN_REF_IMAGE" ]]; then
  echo "[Config] RERUN_REF_IMAGE=$RERUN_REF_IMAGE"
  if [[ -n "$RERUN_SINGLE_OBJECT" ]]; then
    echo "[Config] RERUN_SINGLE_OBJECT=$RERUN_SINGLE_OBJECT"
  fi
fi
echo "[Config] FLUX_MODE=$FLUX_MODE_CANONICAL"
echo "[Config] FLUX_SEED=$FLUX_SEED_INT"
echo "[Config] FLUX_SIZE=${FLUX_OUT_WIDTH_INT}x${FLUX_OUT_HEIGHT_INT}"
echo "[Config] FLUX_MATCH_IMAGE_SIZE=$FLUX_MATCH_IMAGE_SIZE_CANONICAL"
echo "[Config] FLUX_USE_RGB_CROP_REF=$FLUX_USE_RGB_CROP_REF_BOOL"
if [[ -n "$FLUX_OBJ_NAME" ]]; then
  echo "[Config] FLUX_OBJ_NAME=$FLUX_OBJ_NAME"
fi
if [[ -n "$FLUX_GPU" ]]; then
  echo "[Config] FLUX_GPU=$FLUX_GPU"
fi
if [[ -n "$FLUX_PROMPT_AMODAL" ]]; then
  echo "[Config] FLUX_PROMPT_AMODAL=<custom>"
fi
if [[ -n "$FLUX_PROMPT_VIEW" ]]; then
  echo "[Config] FLUX_PROMPT_VIEW=<custom>"
fi
echo "[Config] QWEN_LABEL_CATEGORY_ENABLE=$QWEN_LABEL_CATEGORY_ENABLE_BOOL"
echo "[Config] QWEN_LABEL_CATEGORY_MODE_INPUT=$QWEN_LABEL_CATEGORY_MODE"
echo "[Config] QWEN_LABEL_CATEGORY_MODE=$QWEN_LABEL_CATEGORY_MODE_EFFECTIVE"
echo "[Config] QWEN_LABEL_CATEGORY_STRICT=$QWEN_LABEL_CATEGORY_STRICT_BOOL"
if [[ -n "$QWEN_LABEL_CATEGORY_MODEL" ]]; then
  echo "[Config] QWEN_LABEL_CATEGORY_MODEL=$QWEN_LABEL_CATEGORY_MODEL"
fi
echo "[Config] QWEN_CATEGORY_PASS=$QWEN_CATEGORY_PASS_EFFECTIVE"
echo "[Config] QWEN_CATEGORY_PASS_STRICT=$QWEN_CATEGORY_PASS_STRICT_EFFECTIVE"
echo "[Config] SAM_MIN_OBJ_AREA=$SAM_MIN_OBJ_AREA_INT"
if [[ -n "$ADD_LABELS" ]]; then
  echo "[Config] ADD_LABELS=$ADD_LABELS"
  echo "[Config] ADD_LABEL_CATEGORY=$ADD_LABEL_CATEGORY"
  echo "[Config] ADD_LABEL_OVERWRITE_CATEGORY=$ADD_LABEL_OVERWRITE_CATEGORY_BOOL"
fi
if [[ -n "$PRUNE_LABELS" ]]; then
  echo "[Config] PRUNE_LABELS=$PRUNE_LABELS"
fi
if [[ -n "$MERGE_MASK_LABELS" ]]; then
  echo "[Config] MERGE_MASK_LABELS=$MERGE_MASK_LABELS"
  if [[ -n "$MERGE_MASK_OUTPUT_LABEL" ]]; then
    echo "[Config] MERGE_MASK_OUTPUT_LABEL=$MERGE_MASK_OUTPUT_LABEL"
  fi
  if [[ -n "$MERGE_MASK_CATEGORY" ]]; then
    echo "[Config] MERGE_MASK_CATEGORY=$MERGE_MASK_CATEGORY"
  fi
fi
if [[ "$QWEN_BACKEND" == "api" ]]; then
  echo "[Config] QWEN_API_MODEL=$QWEN_API_MODEL"
  echo "[Config] QWEN_API_MODEL_LIST=$QWEN_API_MODEL_LIST"
  echo "[Config] QWEN_MAX_NEW_TOKENS=$QWEN_MAX_NEW_TOKENS_INT"
  if [[ -n "$QWEN_CATEGORY_API_MODEL" ]]; then
    echo "[Config] QWEN_CATEGORY_API_MODEL=$QWEN_CATEGORY_API_MODEL"
  else
    echo "[Config] QWEN_CATEGORY_API_MODEL=<same as QWEN_API_MODEL>"
  fi
  echo "[Config] QWEN_CATEGORY_MAX_NEW_TOKENS=$QWEN_CATEGORY_MAX_NEW_TOKENS_INT"
  echo "[Config] QWEN_API_KEY_ENV=$QWEN_API_KEY_ENV"
else
  echo "[Config] QWEN_MODEL=${QWEN_MODEL:-<default in qwen script>}"
fi

FAILED_STEPS=()
if [[ "$CONTINUE_ON_ERROR_BOOL" == "1" ]]; then
  : >"$ERROR_LOG"
fi

for s in "${STEPS[@]}"; do
  if [[ "$CONTINUE_ON_ERROR_BOOL" == "1" ]]; then
    step_log="${STEP_LOG_DIR}/step_${s}.log"
    : >"$step_log"
    set +e
    ( set -e; run_step "$s" ) > >(tee -a "$step_log") 2> >(tee -a "$step_log" >&2)
    rc=$?
    set -e
    if [[ "$rc" -ne 0 ]]; then
      echo "[Warn] Step $s failed (rc=$rc). Continue to next step."
      echo "[Warn] Step log: $step_log"
      record_step_error "$s" "$rc" "$step_log"
      FAILED_STEPS+=("$s")
      continue
    fi
  else
    run_step "$s"
  fi
done

if [[ "${#FAILED_STEPS[@]}" -gt 0 ]]; then
  echo "[Warn] Completed with failed steps: ${FAILED_STEPS[*]}"
  echo "[Warn] Error report: $ERROR_LOG"
fi

echo "[Done] Requested steps completed."
