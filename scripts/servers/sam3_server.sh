#!/usr/bin/env bash
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../configs/paths.sh"
exec bash "$MASKING_DIR/sam3_server_ctl.sh" "$@"
