#!/usr/bin/env bash
# OVOW — 图片批量(多卡并行,每卡一张图)
#   bash scripts/run_image_batch.sh --scene-dir DIR [--out DIR] [--gpus "0,1,2,3"] [--max-per-gpu N] [steps...]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../configs/paths.sh"
exec bash "$ENGINE_DIR/run_steps_scene_image_pipeline_batch.sh" "$@"
