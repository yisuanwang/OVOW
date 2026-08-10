#!/usr/bin/env bash
# OVOW — opg 常驻服务(step6 静态重建 + deform 位姿;模型载一次跨视频复用)
#   bash scripts/servers/opg_server.sh start|ensure|status|stop [--gpu N]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../configs/paths.sh"
exec bash "$ENGINE_DIR/tools/model_server/opg_server_ctl.sh" "$@"
