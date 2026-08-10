#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SCENES="${1:-${SCENES:-1}}"
CONFIG="${2:-${CONFIG:-"$SCRIPT_DIR/config/batch_config_example_legacy_rap.json"}}"
shift $(( $# > 0 ? 1 : 0 ))
shift $(( $# > 0 ? 1 : 0 ))

if [[ ! -f "$CONFIG" ]]; then
  echo "[ERR] Config not found: $CONFIG" >&2
  exit 1
fi

python "$SCRIPT_DIR/batch_scene_pipeline_rap.py" \
  --config "$CONFIG" \
  --scenes "$SCENES" \
  "$@"
