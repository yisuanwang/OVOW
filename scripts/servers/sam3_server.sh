#!/usr/bin/env bash
# OVOW — SAM3 常驻服务(step2 逐帧掩码;跨视频零重载)
#   bash scripts/servers/sam3_server.sh start|ensure|status|stop [--gpu N]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../configs/paths.sh"
exec bash "$MASKING_DIR/sam3_server_ctl.sh" "$@"
