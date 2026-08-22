#!/usr/bin/env bash
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../configs/paths.sh"

HAS_STEPS=0
for a in "$@"; do [[ "$a" =~ ^[0-9]+$ ]] && HAS_STEPS=1; done
DEFAULT_STEPS=(1 2 3 4 5 6 7 8 10 13 14 17 18)

QWEN_ARGS=()
[[ -n "${QWEN_BACKEND:-}" ]] && QWEN_ARGS=(--qwen-backend "$QWEN_BACKEND")

DASHSCOPE_API_KEY="$(ovow_api_key)" \
  bash "$ENGINE_DIR/run_steps_scene_pipeline.sh" \
    --recon-backbone uplegacy --new-workspace 1 \
    --deform-force-scale 1 --deform-force-poses 1 \
    "${QWEN_ARGS[@]}" "$@" $( [[ $HAS_STEPS -eq 0 ]] && echo "${DEFAULT_STEPS[@]}" )
