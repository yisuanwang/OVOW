#!/usr/bin/env bash
# OVOW — 视频批量(常驻服务,模型整批只载一次)
#   bash scripts/run_video_batch.sh (--video-dir DIR | --videos a,b,c) [--gpu N] [--out DIR]
#                                    [--steps "..."]
# 起一次 opg-server + sam3-server → 逐视频跑完整链路(step6/step8/step2 走常驻)→ 停。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../configs/paths.sh"
exec bash "$ENGINE_DIR/tools/model_server/run_fullpipe_batch.sh" "$@"
