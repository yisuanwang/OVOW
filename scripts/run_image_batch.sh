#!/usr/bin/env bash
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../configs/paths.sh"
exec bash "$ENGINE_DIR/run_steps_scene_image_pipeline_batch.sh" "$@"
