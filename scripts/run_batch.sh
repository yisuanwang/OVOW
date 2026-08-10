#!/usr/bin/env bash
# OVOW — 多卡常驻批量(10 万级)。给一个输入文件夹,一条命令跑完所有图片/视频。
#   bash scripts/run_batch.sh --in DIR --gpus 0,1,2,3,4,5,6,7 [--out DIR]
#                             [--kinds both|image|video] [--retries 1] [--retry-failed]
#                             [--per-gpu 1] [--dry-run]
#
# 每卡起 1 个常驻 opg-server(模型只载一次)→ 各卡自取下一个未处理项跑完整链路
# (step6/视频 step8 走本卡常驻)→ 断点续跑、失败隔离 → 全部跑完自动停服务。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../configs/paths.sh"

# 把 OVOW 配置注入编排器(引擎位置 / opg 解释器 / API key 文件)
export OVOW_ENGINE_DIR="$ENGINE_DIR"
export OPG_PY="$OPG_PY"
export APIKEY_FILE="$APIKEY_FILE"

exec "$OPG_PY" "$ENGINE_DIR/tools/model_server/run_pool_batch.py" "$@"
