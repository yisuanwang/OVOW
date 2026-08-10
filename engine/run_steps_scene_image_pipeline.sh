#!/usr/bin/env bash
set -euo pipefail

ORIG_ARGS=("$@")

SCENE_DIR=""
NAME=""
RUN_DIR=""
OUT="@OVOW_OUTPUTS@"
OUT_EXPLICIT="0"
REPO="@ENGINE_DIR@"
# api 模式只需 openai/torch/PIL/numpy，本机无 qwen3vl 环境，复用 opg
QWEN_PY="@OPG_PY@"
SAM3_PY="@SAM3_PY@"
OPG_PY="@OPG_PY@"
BLENDER_BIN="@BLENDER_BIN@"
# 允许裸命令名(如默认 blender):归一成绝对路径,后续 [[ -x ]] 判据才可靠
BLENDER_BIN="$(command -v "$BLENDER_BIN" 2>/dev/null || echo "$BLENDER_BIN")"
BLENDER_LIB="@BLENDER_LIB@"
HDR_PY="@HDR_PY@"
INTRHDR_REPO="@OVOW_ROOT@/IntrinsicHDR"
INTRHDR_RUNNER="@ENGINE_DIR@/tools/run_intrhdr_media.sh"

STEP12_SCRIPT="@MASKING_DIR@/qwen_sam3_single_image_masks.py"
PIPELINE_SINGLE_IMAGE="@ENGINE_DIR@/pipeline_single_image.py"
BATCH_CONFIG="@ENGINE_DIR@/config/batch_config_example_legacy.json"
RECON_BACKBONE="config"
COMPOSE_IMAGE_SCRIPT="@ENGINE_DIR@/tools/compose_side_by_side_image.py"

QWEN_MODEL="Qwen/Qwen3-VL-8B-Instruct"
QWEN_BACKEND="api"
QWEN_API_MODEL="qwen3.5-plus-2026-02-15"
QWEN_API_MODEL_LIST="qwen3.5-flash-2026-02-23,qwen3.5-plus-2026-02-15,qwen3.5-flash,qwen3.5-122b-a10b,qwen3.5-35b-a3b"
QWEN_API_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_API_KEY_ENV="DASHSCOPE_API_KEY"
QWEN_API_KEY=""   # 从 $QWEN_API_KEY_ENV(默认 DASHSCOPE_API_KEY)读取;入口脚本经 ovow_api_key 注入
MASK_BACKEND="sam3"
FORCE_STEP1="0"
FORCE_STEP2="0"
SAM_MIN_OBJ_AREA="200"
SAM3_CONF_THRESH="0.35"

PLANE_NUM="10"
PLANE_BOTTOM="0.03"
GRAVITY_SIGN_MODE="camera_up"
GRAVITY_SIGN_SAMPLES="5"

PHYSICS_ENABLE="0"
PHYSICS_BOTTOM="0.10"
PHYSICS_ITERS="2"
PHYSICS_MAX_DROP="1.0"
PHYSICS_ALLOW_DOWN="1"
PHYSICS_CONTACT="1"

LOCK_STATIC="1"
LOCK_STATIC_MODE="full"
STEP18_UNLIT_TEXTURE="1"
STEP18_HDR=""
STEP14_EXPORT_CAMERA="0"
STEP14_KEEP_WORLD_COORD="0"

RERUN_OBJECTS=""
RERUN_ONLY_FAILED="1"
RERUN_ANCHOR_FRAME="-1"
RERUN_REF_MAP=""
RERUN_REF_IMAGE=""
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
FLUX_KLEIN_9B_MODEL_PATH="@CKPTS@/flux2/flux-2-klein-9b.safetensors"
FLUX_AE_MODEL_PATH="@CKPTS@/flux2/ae.safetensors"
FLUX_QWEN3_8B_MODEL_PATH="@CKPTS@/flux2/text_encoder"
FLUX_QWEN3_8B_TOKENIZER_PATH="@CKPTS@/flux2/tokenizer"

STEPS=()
STATE_JSON=""
SUMMARY_JSON=""
CFG_MAIN=""
CFG_RIGID=""
CFG_EFFECTIVE=""
SCENE_JSON=""
LABELS_JSON=""

usage() {
  cat <<USAGE
Usage:
  bash run_steps_scene_image_pipeline.sh --scene-dir /path/to/scene_dir [options] <step> [step ...]

Main options:
  --scene-dir DIR
  --name NAME
  --run-dir DIR
  --out DIR
  --qwen-backend api|local
  --qwen-model PATH
  --qwen-api-model NAME
  --qwen-api-model-list LIST
  --qwen-api-base-url URL
  --qwen-api-key-env ENV
  --mask-backend sam3
  --force-step1 0|1
  --force-step2 0|1
  --sam-min-obj-area N
  --plane-num N
  --plane-bottom X
  --gravity-sign-mode camera_up|object_region|auto|none
  --gravity-sign-samples N
  --physics-enable 0|1
  --physics-bottom X
  --physics-iters N
  --physics-max-drop X
  --physics-allow-down 0|1
  --physics-contact 0|1
  --sam3-conf-thresh X
  --batch-config PATH
  --recon-backbone config|legacy|trellis2|pixal3d
  --lock-static 0|1
  --lock-static-mode full|rot_only|off
  --step14-export-camera 0|1
  --step14-keep-world-coord 0|1
  --step18-unlit-texture 0|1

  Step 16 options:
    --rerun-objects OBJ1,OBJ2
    --rerun-only-failed 0|1
    --rerun-anchor-frame N
    --rerun-ref-map PATH
    --ref-image PATH
    --flux

  Step 18 options:
    --hdr PATH|auto

Step 19 options:
  --flux-obj-name OBJS
  --flux-mode amodal|view
  --flux-seed N
  --flux-width N
  --flux-height N
  --flux-match-image-size V
  --flux-use-rgb-crop-ref 0|1
  --flux-gpu ID
  --flux-prompt-amodal T
  --flux-prompt-view T

  Steps: 1 2 6 7 13 14 15 16 17 18 19

Note:
  If --scene-dir directly contains image files, the script will auto-create one
  subfolder per image and run the selected steps inside each image folder.
USAGE
}

trim_spaces() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  echo "$s"
}

parse_csv_items() {
  local raw="$1"
  IFS="," read -r -a items <<<"$raw"
  local out=()
  local item
  for item in "${items[@]}"; do
    item="$(trim_spaces "$item")"
    [[ -n "$item" ]] && out+=("$item")
  done
  if [[ "${#out[@]}" -le 0 ]]; then
    echo "ERROR: requires at least one object, got: '$raw'" >&2
    exit 1
  fi
  printf "%s\n" "${out[@]}"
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

normalize_bool() {
  local raw="${1:-}"
  local v
  v="$(echo "$raw" | tr "[:upper:]" "[:lower:]")"
  case "$v" in
    1|true|yes|on) echo "1" ;;
    0|false|no|off) echo "0" ;;
    *) echo "ERROR: invalid boolean '$raw' (use true/false or 1/0)" >&2; exit 1 ;;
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
import sys
raw = sys.argv[1]
try:
    val = float(raw)
except Exception:
    print(f"ERROR: invalid float '{raw}'", file=sys.stderr)
    raise SystemExit(1)
if val in (float("inf"), float("-inf")) or val != val:
    print(f"ERROR: invalid float '{raw}'", file=sys.stderr)
    raise SystemExit(1)
print(raw)
PY
}

normalize_lock_static_mode() {
  local raw="${1:-}"
  local mode
  mode="$(echo "$raw" | tr "[:upper:]" "[:lower:]")"
  case "$mode" in
    full|all|1|true|yes|on) echo "full" ;;
    rot_only|rot|rotation|rotation_only) echo "rot_only" ;;
    off|none|0|false|no|disable|disabled) echo "off" ;;
    *) echo "ERROR: invalid lock-static mode '$raw' (use full|rot_only|off)" >&2; exit 1 ;;
  esac
}

normalize_recon_backbone() {
  local raw="${1:-}"
  local mode
  mode="$(echo "$raw" | tr "[:upper:]" "[:lower:]")"
  case "$mode" in
    ""|config|default|batch|batch_config) echo "config" ;;
    legacy|hi3dgen|amodal3r) echo "legacy" ;;
    trellis2|trellis.2|t2|viat2) echo "trellis2" ;;
    pixal3d|pix3d|pixal) echo "pixal3d" ;;
    *) echo "ERROR: invalid --recon-backbone '$raw' (use config|legacy|trellis2|pixal3d)" >&2; exit 1 ;;
  esac
}

normalize_flux_mode() {
  local raw="${1:-}"
  local mode
  mode="$(echo "$raw" | tr "[:upper:]" "[:lower:]")"
  case "$mode" in
    amodal|complete|completion) echo "amodal" ;;
    view|novel|novel_view|novel-view) echo "view" ;;
    *) echo "ERROR: invalid flux mode '$raw' (use amodal|view)" >&2; exit 1 ;;
  esac
}

normalize_flux_match_image_size() {
  local raw="${1:-}"
  local mode
  mode="$(echo "$raw" | tr "[:upper:]" "[:lower:]")"
  if [[ "$mode" == "none" || -z "$mode" ]]; then
    echo "none"
    return
  fi
  if [[ "$mode" =~ ^[0-9]+$ ]]; then
    echo "$mode"
    return
  fi
  echo "ERROR: invalid --flux-match-image-size '$raw'" >&2
  exit 1
}

materialize_scene_dirs_if_needed() {
  local raw_dir="$1"
  python3 - "$raw_dir" <<'PY'
from pathlib import Path
import re
import shutil
import sys

root = Path(sys.argv[1]).expanduser().resolve()
exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".webp", ".WEBP"}

if not root.is_dir():
    raise SystemExit(f"ERROR: scene dir not found: {root}")

scene_markers = (
    (root / "scene.json").exists()
    or (root / "masks").exists()
    or (root / "mask_summary.json").exists()
)
image_files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix in exts)

if scene_markers:
    print("passthrough")
    print(str(root))
    raise SystemExit(0)

if len(image_files) == 1:
    print("passthrough")
    print(str(root))
    raise SystemExit(0)

if not image_files:
    child_scene_dirs = []
    for child in sorted(p for p in root.iterdir() if p.is_dir()):
        child_markers = (
            (child / "scene.json").exists()
            or (child / "masks").exists()
            or (child / "mask_summary.json").exists()
        )
        child_images = [p for p in child.iterdir() if p.is_file() and p.suffix in exts]
        if child_markers or len(child_images) == 1:
            child_scene_dirs.append(str(child.resolve()))
    if child_scene_dirs:
        print("children")
        for scene_dir in child_scene_dirs:
            print(scene_dir)
        raise SystemExit(0)
    print("passthrough")
    print(str(root))
    raise SystemExit(0)

def sanitize(name: str) -> str:
    s = name.strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "image"

used = set()
scene_dirs = []
for image_path in image_files:
    base = sanitize(image_path.stem)
    if base in used:
        base = sanitize(f"{image_path.stem}_{image_path.suffix.lstrip('.').lower()}")
    idx = 2
    candidate = base
    while candidate in used:
        candidate = f"{base}_{idx}"
        idx += 1
    used.add(candidate)

    scene_dir = root / candidate
    scene_dir.mkdir(parents=True, exist_ok=True)
    target_image = scene_dir / image_path.name
    if not target_image.exists():
        try:
            target_image.hardlink_to(image_path)
        except Exception:
            shutil.copy2(str(image_path), str(target_image))
    scene_dirs.append(scene_dir)

print("materialized")
for scene_dir in scene_dirs:
    print(str(scene_dir))
PY
}

default_scene_name_for_scene() {
  local scene_dir="$1"
  python3 - "$scene_dir" <<'PY'
from pathlib import Path
import json
import sys

scene_dir = Path(sys.argv[1]).expanduser().resolve()
scene_json = scene_dir / "scene.json"
image_path = None

if scene_json.exists():
    try:
        payload = json.loads(scene_json.read_text(encoding="utf-8"))
    except Exception:
        payload = {}
    image_name = str(payload.get("image") or "").strip()
    if image_name:
        cand = (scene_dir / image_name).resolve()
        if cand.is_file():
            image_path = cand

if image_path is None:
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".webp", ".WEBP"}
    images = sorted(p for p in scene_dir.iterdir() if p.is_file() and p.suffix in exts)
    if len(images) == 1:
        image_path = images[0].resolve()
    elif images:
        image_path = images[0].resolve()

print(image_path.stem if image_path is not None else scene_dir.name)
PY
}

default_output_root_for_scene() {
  local scene_dir="$1"
  python3 - "$scene_dir" <<'PY'
from pathlib import Path
import json
import sys

scene_dir = Path(sys.argv[1]).expanduser().resolve()
scene_json = scene_dir / "scene.json"
image_path = None

if scene_json.exists():
    try:
        payload = json.loads(scene_json.read_text(encoding="utf-8"))
    except Exception:
        payload = {}
    image_name = str(payload.get("image") or "").strip()
    if image_name:
        cand = (scene_dir / image_name).resolve()
        if cand.is_file():
            image_path = cand

if image_path is None:
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".webp", ".WEBP"}
    images = sorted(p for p in scene_dir.iterdir() if p.is_file() and p.suffix in exts)
    if len(images) == 1:
        image_path = images[0].resolve()
    elif images:
        image_path = images[0].resolve()

print(str(scene_dir.resolve()))
PY
}

forward_args_without_scene_dir() {
  local out=()
  local skip_next="0"
  local arg
  for arg in "${ORIG_ARGS[@]}"; do
    if [[ "$skip_next" == "1" ]]; then
      skip_next="0"
      continue
    fi
    case "$arg" in
      --scene-dir)
        skip_next="1"
        continue
        ;;
      --scene-dir=*)
        continue
        ;;
      *)
        out+=("$arg")
        ;;
    esac
  done
  if [[ "${#out[@]}" -gt 0 ]]; then
    printf '%s\n' "${out[@]}"
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scene-dir) SCENE_DIR="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --out) OUT="$2"; OUT_EXPLICIT="1"; shift 2 ;;
    --qwen-backend) QWEN_BACKEND="$2"; shift 2 ;;
    --qwen-model) QWEN_MODEL="$2"; shift 2 ;;
    --qwen-api-model) QWEN_API_MODEL="$2"; shift 2 ;;
    --qwen-api-model-list) QWEN_API_MODEL_LIST="$2"; shift 2 ;;
    --qwen-api-base-url) QWEN_API_BASE_URL="$2"; shift 2 ;;
    --qwen-api-key-env) QWEN_API_KEY_ENV="$2"; shift 2 ;;
    --mask-backend) MASK_BACKEND="$2"; shift 2 ;;
    --force-step1) FORCE_STEP1="$2"; shift 2 ;;
    --force-step2) FORCE_STEP2="$2"; shift 2 ;;
    --sam-min-obj-area) SAM_MIN_OBJ_AREA="$2"; shift 2 ;;
    --plane-num) PLANE_NUM="$2"; shift 2 ;;
    --plane-bottom) PLANE_BOTTOM="$2"; shift 2 ;;
    --gravity-sign-mode) GRAVITY_SIGN_MODE="$2"; shift 2 ;;
    --gravity-sign-samples) GRAVITY_SIGN_SAMPLES="$2"; shift 2 ;;
    --physics-enable) PHYSICS_ENABLE="$2"; shift 2 ;;
    --physics-bottom) PHYSICS_BOTTOM="$2"; shift 2 ;;
    --physics-iters) PHYSICS_ITERS="$2"; shift 2 ;;
    --physics-max-drop) PHYSICS_MAX_DROP="$2"; shift 2 ;;
    --physics-allow-down) PHYSICS_ALLOW_DOWN="$2"; shift 2 ;;
    --physics-contact) PHYSICS_CONTACT="$2"; shift 2 ;;
    --sam3-conf-thresh) SAM3_CONF_THRESH="$2"; shift 2 ;;
    --batch-config) BATCH_CONFIG="$2"; shift 2 ;;
    --recon-backbone) RECON_BACKBONE="$2"; shift 2 ;;
    --lock-static) LOCK_STATIC="$2"; shift 2 ;;
    --lock-static-mode) LOCK_STATIC_MODE="$2"; shift 2 ;;
    --step14-export-camera) STEP14_EXPORT_CAMERA="$2"; shift 2 ;;
    --step14-keep-world-coord) STEP14_KEEP_WORLD_COORD="$2"; shift 2 ;;
    --step18-unlit-texture) STEP18_UNLIT_TEXTURE="$2"; shift 2 ;;
    --hdr) STEP18_HDR="$2"; shift 2 ;;
    --rerun-objects) RERUN_OBJECTS="$2"; shift 2 ;;
    --rerun-only-failed) RERUN_ONLY_FAILED="$2"; shift 2 ;;
    --rerun-anchor-frame) RERUN_ANCHOR_FRAME="$2"; shift 2 ;;
    --rerun-ref-map) RERUN_REF_MAP="$2"; shift 2 ;;
    --ref-image) RERUN_REF_IMAGE="$2"; shift 2 ;;
    --flux) RERUN_USE_FLUX_REF="1"; shift ;;
    --flux-obj-name) FLUX_OBJ_NAME="$2"; shift 2 ;;
    --flux-mode) FLUX_MODE="$2"; shift 2 ;;
    --flux-seed) FLUX_SEED="$2"; shift 2 ;;
    --flux-width) FLUX_OUT_WIDTH="$2"; shift 2 ;;
    --flux-height) FLUX_OUT_HEIGHT="$2"; shift 2 ;;
    --flux-match-image-size) FLUX_MATCH_IMAGE_SIZE="$2"; shift 2 ;;
    --flux-use-rgb-crop-ref) FLUX_USE_RGB_CROP_REF="$2"; shift 2 ;;
    --flux-gpu) FLUX_GPU="$2"; shift 2 ;;
    --flux-prompt-amodal) FLUX_PROMPT_AMODAL="$2"; shift 2 ;;
    --flux-prompt-view) FLUX_PROMPT_VIEW="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    --*) echo "ERROR: unknown option $1" >&2; usage; exit 1 ;;
    *) STEPS+=("$1"); shift ;;
  esac
done

[[ -n "$SCENE_DIR" ]] || { echo "ERROR: --scene-dir is required" >&2; usage; exit 1; }
[[ "${#STEPS[@]}" -gt 0 ]] || { echo "ERROR: at least one step is required" >&2; usage; exit 1; }

if [[ "${OPG_SINGLE_IMAGE_SCENE_PREPARED:-0}" != "1" ]]; then
  mapfile -t _scene_dir_mode_lines < <(materialize_scene_dirs_if_needed "$SCENE_DIR")
  if [[ "${#_scene_dir_mode_lines[@]}" -ge 2 && ( "${_scene_dir_mode_lines[0]}" == "materialized" || "${_scene_dir_mode_lines[0]}" == "children" ) ]]; then
    mapfile -t _forward_args < <(forward_args_without_scene_dir)
    mapfile -t _scene_dir_list < <(printf '%s\n' "${_scene_dir_mode_lines[@]:1}")
    if [[ -n "$NAME" && "${#_scene_dir_list[@]}" -gt 1 ]]; then
      echo "ERROR: --name cannot be used when --scene-dir expands to multiple image scenes." >&2
      exit 1
    fi
    if [[ "${#_scene_dir_list[@]}" -eq 1 ]]; then
      echo "[Info] Use image scene dir: ${_scene_dir_list[0]}"
      SCENE_DIR="${_scene_dir_list[0]}"
    else
      echo "[Info] Found ${#_scene_dir_list[@]} image scenes under: $SCENE_DIR"
      local_scene_dir=""
      for local_scene_dir in "${_scene_dir_list[@]}"; do
        echo "[Batch] Run image scene: $local_scene_dir"
        OPG_SINGLE_IMAGE_SCENE_PREPARED=1 bash "$0" --scene-dir "$local_scene_dir" "${_forward_args[@]}"
      done
      exit 0
    fi
  fi
fi

SCENE_DIR="$(python3 - "$SCENE_DIR" <<'PY'
from pathlib import Path
import sys
print(Path(sys.argv[1]).expanduser().resolve())
PY
)"
[[ -d "$SCENE_DIR" ]] || { echo "ERROR: scene dir not found: $SCENE_DIR" >&2; exit 1; }
NAME="${NAME:-$(default_scene_name_for_scene "$SCENE_DIR")}"
if [[ "$OUT_EXPLICIT" != "1" ]]; then
  OUT="$(default_output_root_for_scene "$SCENE_DIR")"
fi
mkdir -p "$OUT/metadata" "$OUT/recon_ready/$NAME"

STATE_JSON="$OUT/metadata/${NAME}_image_step_state.json"
SUMMARY_JSON="$OUT/metadata/${NAME}_mask_summary.json"
CFG_MAIN="$OUT/recon_ready/$NAME/pipeline_config.json"
CFG_RIGID="$OUT/recon_ready/$NAME/pipeline_config_rigid.json"
CFG_EFFECTIVE="$OUT/recon_ready/$NAME/pipeline_config_effective.json"
SCENE_JSON="$SCENE_DIR/scene.json"
LABELS_JSON="$OUT/metadata/${NAME}_labels.json"

MASK_BACKEND="$(echo "$MASK_BACKEND" | tr "[:upper:]" "[:lower:]")"
QWEN_BACKEND="$(echo "$QWEN_BACKEND" | tr "[:upper:]" "[:lower:]")"
[[ "$QWEN_BACKEND" == "api" || "$QWEN_BACKEND" == "local" ]] || { echo "ERROR: --qwen-backend must be api or local" >&2; exit 1; }
[[ "$MASK_BACKEND" == "sam3" ]] || { echo "ERROR: single-image pipeline only supports --mask-backend sam3" >&2; exit 1; }
if [[ "$QWEN_BACKEND" == "api" ]]; then
  if [[ -n "$QWEN_API_KEY" ]]; then
    export "$QWEN_API_KEY_ENV=$QWEN_API_KEY"
  fi
  if [[ -z "${!QWEN_API_KEY_ENV:-}" ]]; then
    echo "ERROR: API key env '$QWEN_API_KEY_ENV' is empty." >&2
    exit 1
  fi
fi
FORCE_STEP1_BOOL="$(normalize_bool "$FORCE_STEP1")"
FORCE_STEP2_BOOL="$(normalize_bool "$FORCE_STEP2")"
LOCK_STATIC_BOOL="$(normalize_bool "$LOCK_STATIC")"
STEP14_EXPORT_CAMERA_BOOL="$(normalize_bool "$STEP14_EXPORT_CAMERA")"
STEP14_KEEP_WORLD_COORD_BOOL="$(normalize_bool "$STEP14_KEEP_WORLD_COORD")"
STEP18_UNLIT_TEXTURE_BOOL="$(normalize_bool "$STEP18_UNLIT_TEXTURE")"
RERUN_ONLY_FAILED_BOOL="$(normalize_bool "$RERUN_ONLY_FAILED")"
PHYSICS_ENABLE_BOOL="$(normalize_bool "$PHYSICS_ENABLE")"
PHYSICS_ALLOW_DOWN_BOOL="$(normalize_bool "$PHYSICS_ALLOW_DOWN")"
PHYSICS_CONTACT_BOOL="$(normalize_bool "$PHYSICS_CONTACT")"
LOCK_STATIC_MODE_CANONICAL="$(normalize_lock_static_mode "$LOCK_STATIC_MODE")"
RECON_BACKBONE_CANONICAL="$(normalize_recon_backbone "$RECON_BACKBONE")"
FLUX_USE_RGB_CROP_REF_BOOL="$(normalize_bool "$FLUX_USE_RGB_CROP_REF")"
RERUN_ANCHOR_FRAME_INT="$(normalize_int "$RERUN_ANCHOR_FRAME")"
SAM_MIN_OBJ_AREA_INT="$(normalize_int "$SAM_MIN_OBJ_AREA")"
PLANE_NUM_INT="$(normalize_int "$PLANE_NUM")"
GRAVITY_SIGN_SAMPLES_INT="$(normalize_int "$GRAVITY_SIGN_SAMPLES")"
PHYSICS_ITERS_INT="$(normalize_int "$PHYSICS_ITERS")"
PLANE_BOTTOM_FLOAT="$(normalize_float "$PLANE_BOTTOM")"
PHYSICS_BOTTOM_FLOAT="$(normalize_float "$PHYSICS_BOTTOM")"
PHYSICS_MAX_DROP_FLOAT="$(normalize_float "$PHYSICS_MAX_DROP")"
FLUX_OUT_WIDTH_INT="$(normalize_int "$FLUX_OUT_WIDTH")"
FLUX_OUT_HEIGHT_INT="$(normalize_int "$FLUX_OUT_HEIGHT")"
FLUX_MODE_CANONICAL="$(normalize_flux_mode "$FLUX_MODE")"
FLUX_MATCH_IMAGE_SIZE_CANONICAL="$(normalize_flux_match_image_size "$FLUX_MATCH_IMAGE_SIZE")"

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

if [[ -n "$RERUN_REF_MAP" && ! -f "$RERUN_REF_MAP" ]]; then
  echo "ERROR: --rerun-ref-map file not found: $RERUN_REF_MAP" >&2
  exit 1
fi
if [[ -n "$RERUN_REF_IMAGE" && ! -f "$RERUN_REF_IMAGE" ]]; then
  echo "ERROR: --ref-image file not found: $RERUN_REF_IMAGE" >&2
  exit 1
fi
if [[ "$RERUN_USE_FLUX_REF" == "1" && -n "$RERUN_REF_MAP" ]]; then
  echo "ERROR: --flux and --rerun-ref-map cannot be used together." >&2
  exit 1
fi
if [[ "$RERUN_USE_FLUX_REF" == "1" && -n "$RERUN_REF_IMAGE" ]]; then
  echo "ERROR: --flux and --ref-image cannot be used together." >&2
  exit 1
fi
if [[ "$RERUN_USE_FLUX_REF" == "1" && -z "$RERUN_OBJECTS" ]]; then
  echo "ERROR: --flux requires --rerun-objects." >&2
  exit 1
fi
if [[ -n "$RERUN_REF_IMAGE" && -n "$RERUN_REF_MAP" ]]; then
  echo "ERROR: --ref-image and --rerun-ref-map cannot be used together." >&2
  exit 1
fi
if [[ -n "$RERUN_REF_IMAGE" && -n "$RERUN_OBJECTS" ]]; then
  obj_count="$(parse_csv_items "$RERUN_OBJECTS" | wc -l | tr -d " ")"
  if [[ "$obj_count" -ne 1 ]]; then
    echo "ERROR: --ref-image requires exactly one --rerun-objects object." >&2
    exit 1
  fi
fi

state_get() {
  local key="$1"
  python3 - "$STATE_JSON" "$key" <<'PY'
import json
import pathlib
import sys
p = pathlib.Path(sys.argv[1])
k = sys.argv[2]
if not p.exists():
    print("")
    raise SystemExit
try:
    d = json.loads(p.read_text(encoding="utf-8"))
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
  python3 - "$STATE_JSON" "$key" "$val" <<'PY'
import json
import pathlib
import sys
p = pathlib.Path(sys.argv[1])
k = sys.argv[2]
v = sys.argv[3]
d = {}
if p.exists():
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        d = {}
d[k] = v
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(d, indent=2), encoding="utf-8")
print(f"[state] {k}={v}")
PY
}

timestamp_now() {
  date "+%Y-%m-%dT%H:%M:%S%z"
}

steps_csv() {
  local IFS=","
  echo "${STEPS[*]}"
}

step_name_for_id() {
  case "${1:-}" in
    1) echo "Qwen labels" ;;
    2) echo "Build masks" ;;
    6) echo "Rigid reconstruction" ;;
    7) echo "Plane + rigid/static physics" ;;
    13) echo "Export pre-physics GLB" ;;
    14) echo "Export physics GLB" ;;
    15) echo "Generate intrinsic HDR EXR" ;;
    16) echo "Rerun failed step-6 objects" ;;
    17) echo "Render white split image" ;;
    18) echo "Render textured split image" ;;
    19) echo "FLUX.2 single-reference edit" ;;
    *) echo "Unknown" ;;
  esac
}

CURRENT_STEP_ID=""
CURRENT_STEP_NAME=""
PIPELINE_FINAL_STATUS=""

init_pipeline_state() {
  state_set scene_dir "$SCENE_DIR"
  state_set scene_name "$NAME"
  state_set out_root "$OUT"
  state_set requested_steps "$(steps_csv)"
  state_set total_steps "${#STEPS[@]}"
  state_set pipeline_status "ready"
  state_set current_step ""
  state_set current_step_name ""
  state_set current_step_status ""
  state_set failed_step ""
  state_set failed_step_name ""
  state_set interrupt_signal ""
  state_set started_at "$(timestamp_now)"
  state_set finished_at ""
}

mark_step_started() {
  local step="$1"
  CURRENT_STEP_ID="$step"
  CURRENT_STEP_NAME="$(step_name_for_id "$step")"
  state_set pipeline_status "running"
  state_set current_step "$CURRENT_STEP_ID"
  state_set current_step_name "$CURRENT_STEP_NAME"
  state_set current_step_status "running"
  state_set current_step_started_at "$(timestamp_now)"
}

mark_step_finished() {
  local step="$1"
  local step_name="${CURRENT_STEP_NAME:-$(step_name_for_id "$step")}"
  state_set last_completed_step "$step"
  state_set last_completed_step_name "$step_name"
  state_set last_completed_at "$(timestamp_now)"
  state_set current_step ""
  state_set current_step_name ""
  state_set current_step_status "completed"
  state_set current_step_started_at ""
  CURRENT_STEP_ID=""
  CURRENT_STEP_NAME=""
}

mark_step_failed() {
  local status="$1"
  if [[ -n "$CURRENT_STEP_ID" ]]; then
    state_set current_step "$CURRENT_STEP_ID"
    state_set current_step_name "$CURRENT_STEP_NAME"
    state_set current_step_status "$status"
    state_set failed_step "$CURRENT_STEP_ID"
    state_set failed_step_name "$CURRENT_STEP_NAME"
  fi
}

on_pipeline_signal() {
  local sig="$1"
  PIPELINE_FINAL_STATUS="interrupted"
  mark_step_failed "interrupted"
  state_set interrupt_signal "$sig"
  exit 130
}

on_pipeline_exit() {
  local rc=$?
  if [[ "$PIPELINE_FINAL_STATUS" == "interrupted" ]]; then
    state_set pipeline_status "interrupted"
    state_set finished_at "$(timestamp_now)"
    return
  fi
  if [[ "$rc" -eq 0 ]]; then
    state_set pipeline_status "completed"
    state_set finished_at "$(timestamp_now)"
    return
  fi
  state_set pipeline_status "failed"
  mark_step_failed "failed"
  state_set finished_at "$(timestamp_now)"
}

mark_inputs_dirty() { state_set inputs_dirty "1"; }
mark_inputs_clean() { state_set inputs_dirty "0"; }

ensure_inputs_clean() {
  local dirty
  dirty="$(state_get inputs_dirty)"
  if [[ "$dirty" == "1" ]]; then
    echo "ERROR: step 1/2 changed scene inputs. Please rerun step 6 before later steps." >&2
    exit 1
  fi
}

resolve_run_dir() {
  if [[ -n "$RUN_DIR" ]]; then
    return
  fi
  RUN_DIR="$(state_get run_dir)"
  if [[ -z "$RUN_DIR" ]]; then
    echo "ERROR: RUN_DIR not set. Please run step 6 first or pass --run-dir." >&2
    exit 1
  fi
}

get_effective_config() {
  local cfg_state
  cfg_state="$(state_get effective_config)"
  if [[ -n "$cfg_state" && -f "$cfg_state" ]]; then
    echo "$cfg_state"
    return
  fi
  if [[ -f "$CFG_EFFECTIVE" ]]; then
    echo "$CFG_EFFECTIVE"
    return
  fi
  echo "$CFG_MAIN"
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
    echo "$pcd_alt"
    return
  fi
  echo "$pcd_main"
}

scene_input_image_path() {
  python3 - "$SCENE_DIR" "$LABELS_JSON" <<'PY'
from pathlib import Path
import json
import sys

scene_dir = Path(sys.argv[1]).expanduser().resolve()
labels_json = Path(sys.argv[2]).expanduser().resolve()
scene_json = scene_dir / "scene.json"
image_path = None

if scene_json.exists():
    try:
        payload = json.loads(scene_json.read_text(encoding="utf-8"))
    except Exception:
        payload = {}
    image_name = str(payload.get("image") or "").strip()
    if image_name:
        cand = (scene_dir / image_name).resolve()
        if cand.is_file():
            image_path = cand

if image_path is None:
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".webp", ".WEBP"}
    images = sorted(p for p in scene_dir.iterdir() if p.is_file() and p.suffix in exts)
    if images:
        image_path = images[0].resolve()

if image_path is None and labels_json.is_file():
    try:
        payload = json.loads(labels_json.read_text(encoding="utf-8"))
    except Exception:
        payload = {}
    for key in ("image", "video"):
        raw = str(payload.get(key) or "").strip()
        if not raw:
            continue
        cand = Path(raw).expanduser()
        if not cand.is_absolute():
            cand = (scene_dir / cand).resolve()
        if cand.is_file():
            image_path = cand
            break

if image_path is None:
    raise SystemExit(f"ERROR: no input image found under {scene_dir}")

print(str(image_path))
PY
}

default_step15_hdr_path() {
  echo "$SCENE_DIR/lighting/scene_intrinsic_hdr.exr"
}

resolve_step18_hdr_path() {
  local hdr_path="${STEP18_HDR:-}"
  if [[ -z "$hdr_path" ]]; then
    echo ""
    return
  fi
  if [[ "$hdr_path" == "auto" ]]; then
    hdr_path="$(state_get step15_hdr_exr)"
    if [[ -z "$hdr_path" || ! -f "$hdr_path" ]]; then
      hdr_path="$SCENE_DIR/lighting/scene_intrinsic_hdr.exr"
    fi
    if [[ ! -f "$hdr_path" && -n "$RUN_DIR" ]]; then
      hdr_path="$RUN_DIR/lighting/scene_intrinsic_hdr.exr"
    fi
  fi
  if [[ ! -f "$hdr_path" ]]; then
    echo "ERROR: HDR EXR not found: $hdr_path" >&2
    exit 1
  fi
  echo "$hdr_path"
}

write_effective_config_from_step6() {
  local run_dir="$1"
  if [[ ! -f "$CFG_MAIN" ]]; then
    return
  fi
  "$OPG_PY" - "$CFG_MAIN" "$CFG_EFFECTIVE" "$run_dir/object_errors_step6.json" "$run_dir" <<'PY'
import json
import sys
from pathlib import Path

cfg_in = Path(sys.argv[1])
cfg_out = Path(sys.argv[2])
err_json = Path(sys.argv[3])
run_dir = Path(sys.argv[4])

cfg = json.loads(cfg_in.read_text(encoding="utf-8"))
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

kept = []
for obj in cfg.get("objects", []):
    name = str(obj.get("name") or obj.get("id") or "").strip()
    category = str(obj.get("category", "")).strip().lower()
    if name and name in failed_names:
        continue
    if name and category in {"static", "rigid"}:
        pose_dir = run_dir / "objects" / name / "pose_result"
        has_pose = (pose_dir / "poses.json").exists() or (pose_dir / "poses_locked.json").exists()
        if not has_pose:
            continue
    kept.append(obj)

cfg["objects"] = kept
cfg_out.parent.mkdir(parents=True, exist_ok=True)
cfg_out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
PY
  state_set effective_config "$CFG_EFFECTIVE"
}

lock_static_poses() {
  local run_dir="$1"
  local cfg
  cfg="$(get_effective_config)"
  if [[ "$LOCK_STATIC_BOOL" != "1" || "$LOCK_STATIC_MODE_CANONICAL" == "off" ]]; then
    return
  fi
  if [[ ! -d "$run_dir" || ! -f "$cfg" ]]; then
    return
  fi
  "$OPG_PY" - "$run_dir" "$cfg" "$LOCK_STATIC_MODE_CANONICAL" <<'PY'
import json
import sys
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
            continue
    else:
        continue
    out = pose_path.parent / "poses_locked.json"
    out.write_text(json.dumps(locked, indent=2), encoding="utf-8")
PY
}

ensure_alignment() {
  local cfg_effective plane_pcd align
  cfg_effective="$(get_effective_config)"
  plane_pcd="$(choose_plane_pcd)"
  align="$RUN_DIR/alignment_plane.json"
  if [[ -f "$align" ]]; then
    local keep="0"
    keep="$(python3 - "$align" "$GRAVITY_SIGN_MODE" <<'PY'
import json
import sys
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
    echo "[Info] Re-fitting alignment with gravity sign mode: $GRAVITY_SIGN_MODE"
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

scene_masks_ready() {
  python3 - "$SCENE_JSON" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.exists():
    print("0")
    raise SystemExit
try:
    data = json.loads(path.read_text(encoding="utf-8"))
except Exception:
    print("0")
    raise SystemExit
objs = data.get("objects", [])
if not isinstance(objs, list) or not objs:
    print("0")
    raise SystemExit
scene_dir = path.parent
for obj in objs:
    mask_rel = str(obj.get("mask") or "").strip()
    if not mask_rel:
        print("0")
        raise SystemExit
    mask_path = (scene_dir / mask_rel).resolve()
    if not mask_path.is_file() or mask_path.stat().st_size <= 0:
        print("0")
        raise SystemExit
print("1")
PY
}

find_first_png() {
  local dir="$1"
  python3 - "$dir" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
files = sorted(p.glob("*.png"))
print(files[0] if files else "")
PY
}

find_flux_ref_image() {
  local run_dir="$1"
  local obj_name="$2"
  local mode="$3"
  "$OPG_PY" - "$run_dir" "$obj_name" "$mode" <<'PY'
import sys
from pathlib import Path
run_dir = Path(sys.argv[1])
obj_name = sys.argv[2]
mode = sys.argv[3]
root = run_dir / "objects" / "fluxoutput" / obj_name
if not root.exists():
    raise SystemExit(f"ERROR: flux output dir not found: {root}")
mode_dir = root / mode
if not mode_dir.exists():
    mode_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not mode_dirs:
        raise SystemExit(f"ERROR: no mode directories in flux output: {root}")
    mode_dir = mode_dirs[-1]
run_dirs = sorted([p for p in mode_dir.iterdir() if p.is_dir()])
if not run_dirs:
    raise SystemExit(f"ERROR: no run directories in flux output: {mode_dir}")
for run_path in sorted(run_dirs, reverse=True):
    candidates = []
    candidates.extend(sorted(run_path.glob("*.png")))
    candidates.extend(sorted((run_path / "outputs").glob("*.png")))
    candidates.extend(sorted((run_path / "output").glob("*.png")))
    for cand in reversed(candidates):
        if cand.is_file():
            print(str(cand.resolve()))
            raise SystemExit(0)
raise SystemExit(f"ERROR: no flux reference image found for object {obj_name} under {root}")
PY
}

init_pipeline_state
trap 'on_pipeline_signal INT' INT
trap 'on_pipeline_signal TERM' TERM
trap 'on_pipeline_exit' EXIT

step1_labels() {
  echo "[Step 1] Qwen labels"
  if [[ -f "$LABELS_JSON" && "$FORCE_STEP1_BOOL" != "1" ]]; then
    echo "[Step 1] Reuse existing $LABELS_JSON"
    state_set labels_json "$LABELS_JSON"
    return
  fi
  "$QWEN_PY" "$STEP12_SCRIPT" \
    --scene-dir "$SCENE_DIR" \
    --scene-name "$NAME" \
    --mode labels \
    --output-root "$OUT" \
    --qwen-backend "$QWEN_BACKEND" \
    --qwen-model "$QWEN_MODEL" \
    --qwen-api-model "$QWEN_API_MODEL" \
    --qwen-api-model-list "$QWEN_API_MODEL_LIST" \
    --qwen-api-base-url "$QWEN_API_BASE_URL" \
    --qwen-api-key-env "$QWEN_API_KEY_ENV"
  test -f "$LABELS_JSON"
  state_set labels_json "$LABELS_JSON"
  mark_inputs_dirty
}

step2_masks() {
  echo "[Step 2] Build single-image masks (${MASK_BACKEND})"
  local ready
  local labels_newer="0"
  ready="$(scene_masks_ready)"
  if [[ -f "$LABELS_JSON" && -f "$SUMMARY_JSON" && "$LABELS_JSON" -nt "$SUMMARY_JSON" ]]; then
    labels_newer="1"
  fi
  if [[ "$FORCE_STEP2_BOOL" != "1" && "$labels_newer" != "1" && "$ready" == "1" && -f "$SUMMARY_JSON" && -f "$CFG_MAIN" ]]; then
    echo "[Step 2] Reuse existing masks/config"
    state_set mask_summary "$SUMMARY_JSON"
    return
  fi
  [[ -f "$LABELS_JSON" ]] || { echo "ERROR: missing $LABELS_JSON. Run step 1 first." >&2; exit 1; }
  "$SAM3_PY" "$STEP12_SCRIPT" \
    --scene-dir "$SCENE_DIR" \
    --scene-name "$NAME" \
    --mode masks \
    --labels-json "$LABELS_JSON" \
    --backend sam3 \
    --output-root "$OUT" \
    --batch-config "$BATCH_CONFIG" \
    --default-category static \
    --min-obj-area "$SAM_MIN_OBJ_AREA_INT" \
    --sam3-ckpt "${SAM3_CKPT:-@SAM3_DIR@/checkpoints/sam3/sam3.pt}" \
    --sam3-confidence-threshold "$SAM3_CONF_THRESH"
  test -f "$SUMMARY_JSON"
  test -f "$CFG_MAIN"
  state_set mask_summary "$SUMMARY_JSON"
  if [[ -f "$SCENE_JSON" ]]; then
    state_set scene_json "$SCENE_JSON"
  fi
  mark_inputs_dirty
}

step6_reconstruct_rigid() {
  echo "[Step 6] Run single-image static+rigid pipeline (recon_backbone=${RECON_BACKBONE_CANONICAL})"
  if [[ ! -f "$CFG_MAIN" ]]; then
    echo "ERROR: missing $CFG_MAIN. Run step 2 first." >&2
    exit 1
  fi
  local step6_batch_config
  step6_batch_config="$(prepare_step6_batch_config "$RECON_BACKBONE_CANONICAL")"
  "$OPG_PY" @ENGINE_DIR@/tools/filter_pipeline_config.py \
    --input "$CFG_MAIN" \
    --output "$CFG_RIGID" \
    --exclude-category deform \
    --drop-missing-masks

  local rigid_count
  rigid_count="$($OPG_PY - "$CFG_RIGID" <<'PY'
import json
import sys
cfg = json.load(open(sys.argv[1], "r", encoding="utf-8"))
objs = cfg.get("objects", [])
print(len(objs) if isinstance(objs, list) else 0)
PY
)"
  if [[ "$rigid_count" -le 0 ]]; then
    echo "ERROR: no valid static/rigid objects remain after filtering masks." >&2
    exit 1
  fi
  "$OPG_PY" - "$CFG_RIGID" "$step6_batch_config" <<'PY'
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
  if [[ -z "$RUN_DIR" ]]; then
    RUN_DIR="$OUT/image_pipeline_$(date +%Y%m%d_%H%M%S)/$NAME"
  fi
  "$OPG_PY" "$PIPELINE_SINGLE_IMAGE" \
    --config "$CFG_RIGID" \
    --run-dir "$RUN_DIR" \
    --continue-on-object-error 1
  test -d "$RUN_DIR"
  state_set step6_recon_backbone "$RECON_BACKBONE_CANONICAL"
  state_set step6_batch_config "$step6_batch_config"
  state_set run_dir "$RUN_DIR"
  write_effective_config_from_step6 "$RUN_DIR"
  lock_static_poses "$RUN_DIR"
  mark_inputs_clean
}

step7_plane_and_rigid_physics() {
  echo "[Step 7] Plane + rigid/static physics"
  ensure_inputs_clean
  resolve_run_dir
  local cfg_effective plane_pcd
  cfg_effective="$(get_effective_config)"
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
  if [[ "$LOCK_STATIC_BOOL" == "1" ]]; then phys_flags+=(--use-locked-static); fi
  if [[ "$PHYSICS_ALLOW_DOWN_BOOL" == "1" ]]; then phys_flags+=(--allow-down); fi
  if [[ "$PHYSICS_CONTACT_BOOL" == "1" ]]; then phys_flags+=(--contact-objects); fi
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

step13_export_prephysics_glb() {
  echo "[Step 13] Export full-scene GLB pre-physics (video-compatible)"
  ensure_inputs_clean
  resolve_run_dir
  local cfg_effective
  cfg_effective="$(get_effective_config)"
  lock_static_poses "$RUN_DIR"
  ensure_alignment

  local glb_args=(
    @ENGINE_DIR@/tools/export_scene_glb_with_deform.py
    --run-dir "$RUN_DIR"
    --config "$cfg_effective"
    --motion-output-root "$OUT/motion324_outputs"
    --motion-manifest "$OUT/motion324_outputs/$NAME/manifest.json"
    --output "$RUN_DIR/scene_anim_blender_aligned_plane_with_deform_prephysics.glb"
    --no-plane
    --coord blender_zup
    --alignment "$RUN_DIR/alignment_plane.json"
    --blender-bin "$BLENDER_BIN"
    --blender-lib "$BLENDER_LIB"
  )
  if [[ "$LOCK_STATIC_BOOL" != "1" ]]; then glb_args+=(--no-locked-static); fi
  "$OPG_PY" "${glb_args[@]}"
}

step14_export_physics_glb() {
  echo "[Step 14] Export full-scene GLB physics (video-compatible)"
  ensure_inputs_clean
  resolve_run_dir
  local cfg_effective
  cfg_effective="$(get_effective_config)"
  lock_static_poses "$RUN_DIR"
  ensure_alignment
  local step14_coord step14_camera_axis step14_world_conv step14_alignment
  local step14_plane_args=()
  step14_coord="blender_zup"
  step14_camera_axis="standard"
  step14_world_conv="identity"
  step14_alignment="$RUN_DIR/alignment_plane.json"
  step14_plane_args=(--plane-z zero)
  if [[ "$STEP14_KEEP_WORLD_COORD_BOOL" == "1" ]]; then
    echo "[Step 14] Keep original world coordinates for export; physics result is preserved via poses_physics.json."
    step14_coord="raw"
    step14_alignment=""
    step14_plane_args=(--no-plane)
  fi
  local glb_args=(
    @ENGINE_DIR@/tools/export_scene_glb_with_deform.py
    --run-dir "$RUN_DIR"
    --config "$cfg_effective"
    --motion-output-root "$OUT/motion324_outputs"
    --motion-manifest "$OUT/motion324_outputs/$NAME/manifest.json"
    --output "$RUN_DIR/scene_anim_blender_physics_with_deform.glb"
    --coord "$step14_coord"
    --blender-bin "$BLENDER_BIN"
    --blender-lib "$BLENDER_LIB"
  )
  if [[ -n "$step14_alignment" ]]; then
    glb_args+=(--alignment "$step14_alignment")
  fi
  glb_args+=("${step14_plane_args[@]}")
  if [[ "$PHYSICS_ENABLE_BOOL" == "1" ]]; then
    glb_args+=(--pose-name poses_physics.json)
  fi
  if [[ "$LOCK_STATIC_BOOL" != "1" ]]; then glb_args+=(--no-locked-static); fi
  "$OPG_PY" "${glb_args[@]}"
  cp -f "$RUN_DIR/scene_anim_blender_physics_with_deform.glb" "$RUN_DIR/scene_anim_blender_physics_projected_contact_v3_yup.glb"

  if [[ "$STEP14_EXPORT_CAMERA_BOOL" == "1" ]]; then
    local result_npz camera_json camera_npz
    result_npz="$RUN_DIR/results/result.npz"
    camera_json="$RUN_DIR/camera_step18_bundle.json"
    camera_npz="$RUN_DIR/camera_step18_bundle.npz"
    [[ -f "$result_npz" ]] || { echo "ERROR: result.npz not found: $result_npz" >&2; exit 1; }
    echo "[Step 14] Export camera bundle matching current GLB coordinates"
    local camera_args=(
      @ENGINE_DIR@/tools/export_step18_camera_bundle.py
      --run-dir "$RUN_DIR"
      --result-npz "$result_npz"
      --coord "$step14_coord"
      --camera-axis "$step14_camera_axis"
      --world-conv "$step14_world_conv"
      --fps 10
      --output-json "$camera_json"
      --output-npz "$camera_npz"
    )
    if [[ -n "$step14_alignment" ]]; then
      camera_args+=(--alignment "$step14_alignment")
    fi
    "$OPG_PY" "${camera_args[@]}"
  fi
}

step15_generate_intrinsic_hdr_exr() {
  echo "[Step 15] Generate intrinsic HDR EXR from input image"

  local input_image out_exr
  input_image="$(scene_input_image_path)"
  [[ -f "$input_image" ]] || { echo "ERROR: input image not found: $input_image" >&2; exit 1; }
  [[ -f "$INTRHDR_RUNNER" ]] || { echo "ERROR: HDR runner not found: $INTRHDR_RUNNER" >&2; exit 1; }
  [[ -f "$INTRHDR_REPO/inference.py" ]] || { echo "ERROR: IntrinsicHDR repo missing inference.py: $INTRHDR_REPO" >&2; exit 1; }
  [[ -x "$HDR_PY" ]] || { echo "ERROR: HDR python not found: $HDR_PY" >&2; exit 1; }

  out_exr="$(default_step15_hdr_path)"
  mkdir -p "$(dirname "$out_exr")"
  bash "$INTRHDR_RUNNER" \
    --image "$input_image" \
    --output "$out_exr" \
    --project-dir "$INTRHDR_REPO" \
    --python "$HDR_PY"
  state_set step15_hdr_exr "$out_exr"
}

step16_rerun_failed_step6_objects() {
  echo "[Step 16] Rerun failed step-6 objects"
  ensure_inputs_clean
  resolve_run_dir
  local rerun_ref_map_effective="$RERUN_REF_MAP"
  local rerun_ref_image_effective="$RERUN_REF_IMAGE"

  if [[ "$RERUN_USE_FLUX_REF" == "1" ]]; then
    local flux_ref_pairs=()
    local obj_name obj_ref_image
    while IFS= read -r obj_name; do
      [[ -z "$obj_name" ]] && continue
      obj_ref_image="$(find_flux_ref_image "$RUN_DIR" "$obj_name" "$FLUX_MODE_CANONICAL")"
      flux_ref_pairs+=("$obj_name" "$obj_ref_image")
    done < <(parse_csv_items "$RERUN_OBJECTS")
    local ref_map_json="$RUN_DIR/.step16_ref_map_flux.json"
    "$OPG_PY" - "$ref_map_json" "${flux_ref_pairs[@]}" <<'PY'
import json
import sys
from pathlib import Path
out = Path(sys.argv[1])
args = sys.argv[2:]
if len(args) % 2 != 0:
    raise SystemExit("ERROR: invalid flux ref pairs")
payload = {}
for i in range(0, len(args), 2):
    payload[args[i]] = {"ref_image": args[i + 1]}
out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
PY
    rerun_ref_map_effective="$ref_map_json"
    rerun_ref_image_effective=""
  fi

  if [[ -n "$rerun_ref_image_effective" ]]; then
    local obj_name
    obj_name="$(extract_single_csv_item "$RERUN_OBJECTS")"
    local ref_map_json="$RUN_DIR/.step16_ref_map_${obj_name}.json"
    "$OPG_PY" - "$ref_map_json" "$obj_name" "$rerun_ref_image_effective" <<'PY'
import json
import sys
from pathlib import Path
out = Path(sys.argv[1])
out.write_text(json.dumps({sys.argv[2]: {"ref_image": sys.argv[3]}}, indent=2), encoding="utf-8")
PY
    rerun_ref_map_effective="$ref_map_json"
  fi

  local rerun_args=(
    @ENGINE_DIR@/tools/rerun_step6_objects.py
    --run-dir "$RUN_DIR"
    --config "$CFG_MAIN"
    --output-effective-config "$CFG_EFFECTIVE"
  )
  if [[ "$RERUN_ANCHOR_FRAME_INT" -ge 0 ]]; then rerun_args+=(--anchor-frame "$RERUN_ANCHOR_FRAME_INT"); fi
  if [[ -n "$rerun_ref_map_effective" ]]; then rerun_args+=(--ref-map "$rerun_ref_map_effective"); fi
  if [[ -n "$RERUN_OBJECTS" ]]; then
    rerun_args+=(--objects "$RERUN_OBJECTS" --only-failed 0)
  else
    rerun_args+=(--only-failed "$RERUN_ONLY_FAILED_BOOL")
  fi
  "$OPG_PY" "${rerun_args[@]}"
  if [[ -f "$CFG_EFFECTIVE" ]]; then state_set effective_config "$CFG_EFFECTIVE"; fi
  lock_static_poses "$RUN_DIR"
}

step17_render_white_split_image() {
  echo "[Step 17] Render white-model split image"
  ensure_inputs_clean
  resolve_run_dir
  lock_static_poses "$RUN_DIR"
  local cfg_effective result_npz mesh_dir rgba_dir camview_png split_png alias_png first_png
  cfg_effective="$(get_effective_config)"
  result_npz="$RUN_DIR/results/result.npz"
  if [[ ! -f "$result_npz" ]]; then
    echo "ERROR: missing $result_npz" >&2
    local saved_run_dir
    saved_run_dir="$(state_get run_dir)"
    if [[ -n "$saved_run_dir" && "$saved_run_dir" != "$RUN_DIR" ]]; then
      echo "Hint: state file run_dir is $saved_run_dir ; the current --run-dir may be wrong." >&2
    fi
    exit 1
  fi
  [[ -x "$BLENDER_BIN" ]] || { echo "ERROR: Blender not found: $BLENDER_BIN" >&2; exit 1; }
  ensure_alignment
  mesh_dir="$RUN_DIR/scene_mesh_frames_all_world_deform_noalign"
  rgba_dir="$RUN_DIR/fullscene_deform_objseq_white_clay_camview_rgba"
  camview_png="$RUN_DIR/fullscene_deform_objseq_white_clay_camview.png"
  split_png="$RUN_DIR/fullscene_deform_objseq_white_left_rgb_right_split10_h264.png"
  alias_png="$RUN_DIR/fullscene_deform_objseq_white_clay_split10_h264.png"

  local mesh_export_args=(
    @ENGINE_DIR@/tools/export_scene_mesh_frames.py
    --run-dir "$RUN_DIR"
    --config "$cfg_effective"
    --output-dir "$mesh_dir"
    --max-frames 1
  )
  if [[ "$LOCK_STATIC_BOOL" == "1" ]]; then mesh_export_args+=(--use-locked-static); fi
  "$OPG_PY" "${mesh_export_args[@]}"

  rm -rf "$rgba_dir"
  LD_LIBRARY_PATH="$BLENDER_LIB:${LD_LIBRARY_PATH:-}" "$BLENDER_BIN" -b \
    -P @ENGINE_DIR@/tools/blender_render_obj_sequence_with_video_camera.py -- \
    --mesh-dir "$mesh_dir" \
    --result-npz "$result_npz" \
    --output-video "$RUN_DIR/.unused_step17.mp4" \
    --output-rgba-dir "$rgba_dir" \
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
    --fps 10 \
    --max-frames 1
  first_png="$(find_first_png "$rgba_dir")"
  [[ -n "$first_png" && -f "$first_png" ]] || { echo "ERROR: no rendered PNG found in $rgba_dir" >&2; exit 1; }
  "$OPG_PY" "$COMPOSE_IMAGE_SCRIPT" --left "$first_png" --right "$RUN_DIR/rgb/000000.jpg" --left-output "$camview_png" --output "$split_png"
  cp -f "$split_png" "$alias_png"
}

step18_render_textured_split_image() {
  echo "[Step 18] Render textured split image"
  ensure_inputs_clean
  resolve_run_dir
  lock_static_poses "$RUN_DIR"
  local cfg_effective result_npz rgba_dir camview_png split_png alias_png compat_camview_png compat_split_png compat_alias_png first_png hdr_path
  cfg_effective="$(get_effective_config)"
  result_npz="$RUN_DIR/results/result.npz"
  if [[ ! -f "$result_npz" ]]; then
    echo "ERROR: missing $result_npz" >&2
    local saved_run_dir
    saved_run_dir="$(state_get run_dir)"
    if [[ -n "$saved_run_dir" && "$saved_run_dir" != "$RUN_DIR" ]]; then
      echo "Hint: state file run_dir is $saved_run_dir ; the current --run-dir may be wrong." >&2
    fi
    exit 1
  fi
  [[ -x "$BLENDER_BIN" ]] || { echo "ERROR: Blender not found: $BLENDER_BIN" >&2; exit 1; }
  ensure_alignment
  hdr_path="$(resolve_step18_hdr_path)"
  rgba_dir="$RUN_DIR/fullscene_deform_objseq_textured_camview_rgba"
  camview_png="$RUN_DIR/fullscene_deform_objseq_textured_camview.png"
  split_png="$RUN_DIR/fullscene_deform_objseq_textured_left_rgb_right_split10_h264.png"
  alias_png="$RUN_DIR/fullscene_deform_objseq_textured_split10_h264.png"
  compat_camview_png="$RUN_DIR/fullscene_deform_textured_camview.png"
  compat_split_png="$RUN_DIR/fullscene_deform_textured_left_rgb_right_split10_h264.png"
  compat_alias_png="$RUN_DIR/fullscene_deform_textured_split10_h264.png"

  rm -rf "$rgba_dir"
  local render_args=(
    --run-dir "$RUN_DIR"
    --config "$cfg_effective"
    --result-npz "$result_npz"
    --output-video "$RUN_DIR/.unused_step18.mp4"
    --output-rgba-dir "$rgba_dir"
    --alignment "$RUN_DIR/alignment_plane.json"
    --coord blender_zup
    --camera-axis standard
    --world-conv identity
    --bg-gray 1.0
    --world-strength 1.0
    --sun-energy 2.5
    --camera-headlight
    --camera-headlight-type sun
    --camera-headlight-energy 8
    --dark-texture-fallback-ref
    --dark-texture-thresh 40
    --dark-texture-target-p99 110
    --dark-texture-max-gain 8
    --fps 10
    --max-frames 1
  )
  if [[ "$PHYSICS_ENABLE_BOOL" == "1" ]]; then
    render_args+=(--pose-name poses_physics.json --add-plane --plane-scale 1.35 --plane-gray 0.72)
  fi
  if [[ "$LOCK_STATIC_BOOL" == "1" ]]; then render_args+=(--use-locked-static); fi
  if [[ -n "$hdr_path" ]]; then render_args+=(--hdr "$hdr_path"); fi
  if [[ "$STEP18_UNLIT_TEXTURE_BOOL" == "1" ]]; then render_args+=(--unlit-texture --unlit-emission-strength 1.0); fi
  LD_LIBRARY_PATH="$BLENDER_LIB:${LD_LIBRARY_PATH:-}" "$BLENDER_BIN" -b \
    -P @ENGINE_DIR@/tools/blender_render_scene_textured_with_video_camera.py -- \
    "${render_args[@]}"
  first_png="$(find_first_png "$rgba_dir")"
  [[ -n "$first_png" && -f "$first_png" ]] || { echo "ERROR: no rendered PNG found in $rgba_dir" >&2; exit 1; }
  "$OPG_PY" "$COMPOSE_IMAGE_SCRIPT" --left "$first_png" --right "$RUN_DIR/rgb/000000.jpg" --left-output "$camview_png" --output "$split_png"
  cp -f "$split_png" "$alias_png"
  cp -f "$camview_png" "$compat_camview_png"
  cp -f "$split_png" "$compat_split_png"
  cp -f "$split_png" "$compat_alias_png"
}

step19_flux2_single_ref_edit() {
  echo "[Step 19] FLUX.2 single-reference edit"
  ensure_inputs_clean
  resolve_run_dir
  [[ -n "$FLUX_OBJ_NAME" ]] || { echo "ERROR: --flux-obj-name is required for step 19." >&2; exit 1; }
  [[ -x "$FLUX_PY" ]] || { echo "ERROR: flux python not found: $FLUX_PY" >&2; exit 1; }
  [[ -f "$FLUX_STEP19_SCRIPT" ]] || { echo "ERROR: missing step-19 helper script: $FLUX_STEP19_SCRIPT" >&2; exit 1; }
  [[ -d "$FLUX2_REPO" ]] || { echo "ERROR: flux2 repo not found: $FLUX2_REPO" >&2; exit 1; }
  local model_path="${KLEIN_9B_MODEL_PATH:-$FLUX_KLEIN_9B_MODEL_PATH}"
  local ae_path="${AE_MODEL_PATH:-$FLUX_AE_MODEL_PATH}"
  local qwen_model_path="${QWEN3_8B_MODEL_PATH:-$FLUX_QWEN3_8B_MODEL_PATH}"
  local qwen_tokenizer_path="${QWEN3_8B_TOKENIZER_PATH:-$FLUX_QWEN3_8B_TOKENIZER_PATH}"
  local py_path="$FLUX2_REPO/src"

  [[ -f "$model_path" ]] || { echo "ERROR: missing FLUX model file: $model_path" >&2; exit 1; }
  [[ -f "$ae_path" ]] || { echo "ERROR: missing AE model file: $ae_path" >&2; exit 1; }
  [[ -d "$qwen_model_path" ]] || { echo "ERROR: missing Qwen text encoder dir: $qwen_model_path" >&2; exit 1; }
  [[ -d "$qwen_tokenizer_path" ]] || { echo "ERROR: missing Qwen tokenizer dir: $qwen_tokenizer_path" >&2; exit 1; }

  local succeeded=()
  local failed=()
  local out_roots=()
  local obj_name
  while IFS= read -r obj_name; do
    [[ -z "$obj_name" ]] && continue
    local cmd=(
      "$OPG_PY" "$FLUX_STEP19_SCRIPT"
      --run-dir "$RUN_DIR"
      --obj-name "$obj_name"
      --mode "$FLUX_MODE_CANONICAL"
      --flux-python "$FLUX_PY"
      --flux-repo "$FLUX2_REPO"
      --model-name flux.2-klein-9b
      --seed "$FLUX_SEED"
      --out-width "$FLUX_OUT_WIDTH_INT"
      --out-height "$FLUX_OUT_HEIGHT_INT"
      --match-image-size "$FLUX_MATCH_IMAGE_SIZE_CANONICAL"
      --use-rgb-crop-ref "$FLUX_USE_RGB_CROP_REF_BOOL"
      --overwrite-mode-output 1
    )
    if [[ -n "$FLUX_PROMPT_AMODAL" ]]; then cmd+=(--prompt-amodal "$FLUX_PROMPT_AMODAL"); fi
    if [[ -n "$FLUX_PROMPT_VIEW" ]]; then cmd+=(--prompt-view "$FLUX_PROMPT_VIEW"); fi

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
  done < <(parse_csv_items "$FLUX_OBJ_NAME")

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

run_requested_step() {
  local step="$1"
  mark_step_started "$step"
  case "$step" in
    1) step1_labels ;;
    2) step2_masks ;;
    6) step6_reconstruct_rigid ;;
    7) step7_plane_and_rigid_physics ;;
    13) step13_export_prephysics_glb ;;
    14) step14_export_physics_glb ;;
    15) step15_generate_intrinsic_hdr_exr ;;
    16) step16_rerun_failed_step6_objects ;;
    17) step17_render_white_split_image ;;
    18) step18_render_textured_split_image ;;
    19) step19_flux2_single_ref_edit ;;
    *) echo "ERROR: unsupported step in single-image pipeline: $step" >&2; exit 1 ;;
  esac
  mark_step_finished "$step"
}

for step in "${STEPS[@]}"; do
  run_requested_step "$step"
done
