#!/usr/bin/env bash
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../configs/paths.sh"

export OVOW_ENGINE_DIR="$ENGINE_DIR"
export OPG_PY="$OPG_PY"
export APIKEY_FILE="$APIKEY_FILE"

exec "$OPG_PY" "$ENGINE_DIR/tools/model_server/run_pool_batch.py" "$@"
