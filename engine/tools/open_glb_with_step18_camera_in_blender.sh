#!/usr/bin/env bash
set -euo pipefail

BLENDER_BIN="@BLENDER_BIN@"
# 允许裸命令名(如默认 blender):归一成绝对路径,后续 [[ -x ]] 判据才可靠
BLENDER_BIN="$(command -v "$BLENDER_BIN" 2>/dev/null || echo "$BLENDER_BIN")"
BLENDER_LIB="@BLENDER_LIB@"
SCRIPT="@ENGINE_DIR@/tools/blender_import_glb_with_step18_camera.py"
RUN_DIR=""
GLB=""
CAMERA_JSON=""
SAVE_BLEND=""
FPS=""
CLEAR_SCENE="1"
BACKGROUND="0"

usage() {
  cat <<'USAGE'
Usage:
  bash open_glb_with_step18_camera_in_blender.sh --run-dir /path/to/run_dir [options]
  bash open_glb_with_step18_camera_in_blender.sh --glb /path/to/file.glb --camera-json /path/to/camera_step18_bundle.json [options]

Options:
  --run-dir DIR        Run dir containing Step 14 GLB and camera_step18_bundle.json
  --glb PATH           Explicit GLB path
  --camera-json PATH   Explicit camera_step18_bundle.json path
  --blender-bin PATH   Blender binary (default: built-in path)
  --blender-lib PATH   Blender lib dir for LD_LIBRARY_PATH
  --save-blend PATH    Optional .blend output path
  --fps N              Optional FPS override
  --clear-scene 0|1    Reset scene before import (default: 1)
  --background 0|1     Run Blender in background mode (default: 0)
USAGE
}

normalize_bool() {
  local raw="${1:-}"
  local v
  v="$(echo "$raw" | tr '[:upper:]' '[:lower:]')"
  case "$v" in
    1|true|yes|on) echo "1" ;;
    0|false|no|off) echo "0" ;;
    *) echo "ERROR: invalid boolean '$raw'" >&2; exit 1 ;;
  esac
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    --glb) GLB="$2"; shift 2 ;;
    --camera-json) CAMERA_JSON="$2"; shift 2 ;;
    --blender-bin) BLENDER_BIN="$2"; shift 2 ;;
    --blender-lib) BLENDER_LIB="$2"; shift 2 ;;
    --save-blend) SAVE_BLEND="$2"; shift 2 ;;
    --fps) FPS="$2"; shift 2 ;;
    --clear-scene) CLEAR_SCENE="$2"; shift 2 ;;
    --background) BACKGROUND="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "ERROR: unknown option $1" >&2; usage; exit 1 ;;
  esac
done

CLEAR_SCENE="$(normalize_bool "$CLEAR_SCENE")"
BACKGROUND="$(normalize_bool "$BACKGROUND")"

if [[ -n "$RUN_DIR" ]]; then
  RUN_DIR="$(python3 - "$RUN_DIR" <<'PY'
from pathlib import Path
import sys
print(Path(sys.argv[1]).expanduser().resolve())
PY
)"
  [[ -n "$GLB" ]] || GLB="$RUN_DIR/scene_anim_blender_physics_with_deform.glb"
  [[ -n "$CAMERA_JSON" ]] || CAMERA_JSON="$RUN_DIR/camera_step18_bundle.json"
fi

[[ -n "$GLB" ]] || { echo "ERROR: missing --glb or --run-dir" >&2; usage; exit 1; }
[[ -n "$CAMERA_JSON" ]] || { echo "ERROR: missing --camera-json or --run-dir" >&2; usage; exit 1; }
[[ -x "$BLENDER_BIN" ]] || { echo "ERROR: blender not executable: $BLENDER_BIN" >&2; exit 1; }
[[ -d "$BLENDER_LIB" ]] || { echo "ERROR: blender lib dir not found: $BLENDER_LIB" >&2; exit 1; }
[[ -f "$SCRIPT" ]] || { echo "ERROR: import script not found: $SCRIPT" >&2; exit 1; }
[[ -f "$GLB" ]] || { echo "ERROR: glb not found: $GLB" >&2; exit 1; }
[[ -f "$CAMERA_JSON" ]] || { echo "ERROR: camera json not found: $CAMERA_JSON" >&2; exit 1; }

cmd=(
  "$BLENDER_BIN"
)

if [[ "$BACKGROUND" == "1" ]]; then
  cmd+=(-b)
fi

cmd+=(
  -P "$SCRIPT"
  --
  --glb "$GLB"
  --camera-json "$CAMERA_JSON"
)

if [[ "$CLEAR_SCENE" == "1" ]]; then
  cmd+=(--clear-scene)
fi
if [[ -n "$SAVE_BLEND" ]]; then
  cmd+=(--save-blend "$SAVE_BLEND")
fi
if [[ -n "$FPS" ]]; then
  cmd+=(--fps "$FPS")
fi

echo "[Run] ${cmd[*]}"
export LD_LIBRARY_PATH="$BLENDER_LIB:${LD_LIBRARY_PATH:-}"
exec "${cmd[@]}"
