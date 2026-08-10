#!/usr/bin/env bash
# OVOW — 单图 → 3D 场景
#   bash scripts/run_image.sh --image /path/x.png [--name NAME] [--out DIR] [steps...]
#   bash scripts/run_image.sh --scene-dir /path/scene [--out DIR] [steps...]   # 已有 scene 目录时
# --image 会在输出根下物化一个单图 scene 目录再交给引擎(引擎只认 --scene-dir)。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../configs/paths.sh"

IMAGE=""; NAME=""; OUT=""; ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --name)  NAME="$2";  shift 2 ;;
    --out)   OUT="$2";   ARGS+=(--out "$2"); shift 2 ;;
    *)       ARGS+=("$1"); shift ;;
  esac
done

if [[ -n "$IMAGE" ]]; then
  [[ -f "$IMAGE" ]] || { echo "ERROR: image not found: $IMAGE" >&2; exit 1; }
  base="$(basename "$IMAGE")"
  NAME="${NAME:-${base%.*}}"
  SCENE_DIR="${OUT:-$OVOW_OUTPUTS}/scenes/$NAME"
  mkdir -p "$SCENE_DIR"
  cp -f "$IMAGE" "$SCENE_DIR/$base"
  ARGS=(--scene-dir "$SCENE_DIR" --name "$NAME" "${ARGS[@]}")
elif [[ -n "$NAME" ]]; then
  ARGS=(--name "$NAME" "${ARGS[@]}")
fi

# .env 里设 QWEN_BACKEND=local 可离线跑 step1(无 DashScope 账号时);
# 命令行显式传 --qwen-backend 时以命令行为准(后传的参数覆盖先传的)。
QWEN_ARGS=()
[[ -n "${QWEN_BACKEND:-}" ]] && QWEN_ARGS=(--qwen-backend "$QWEN_BACKEND")
DASHSCOPE_API_KEY="$(ovow_api_key)" \
  exec bash "$ENGINE_DIR/run_steps_scene_image_pipeline.sh" "${QWEN_ARGS[@]}" "${ARGS[@]}"
