#!/usr/bin/env bash
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../configs/paths.sh"
exec bash "$ENGINE_DIR/tools/model_server/run_fullpipe_batch.sh" "$@"
