#!/usr/bin/env bash
# OVOW — 单视频 → 4D 场景
#   bash scripts/run_video.sh --name NAME --video /path/x.mp4 [--out DIR]
#        [steps...]
# 默认带上推荐开关(uplegacy 重建骨干 + romav2 + 零迭代 + 进程内常驻)。
# 不传 steps 时跑全链路 1..18。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../configs/paths.sh"

# 若未显式给 steps(末尾纯数字),补全链路默认
HAS_STEPS=0
for a in "$@"; do [[ "$a" =~ ^[0-9]+$ ]] && HAS_STEPS=1; done
DEFAULT_STEPS=(1 2 3 4 5 6 7 8 10 13 14 17 18)

# .env 里设 QWEN_BACKEND=local 可离线跑 step1(无 DashScope 账号时);
# 命令行显式传 --qwen-backend 时以命令行为准(后传的参数覆盖先传的)。
QWEN_ARGS=()
[[ -n "${QWEN_BACKEND:-}" ]] && QWEN_ARGS=(--qwen-backend "$QWEN_BACKEND")

DASHSCOPE_API_KEY="$(ovow_api_key)" \
  bash "$ENGINE_DIR/run_steps_scene_pipeline.sh" \
    --recon-backbone uplegacy --new-workspace 1 \
    --deform-force-scale 1 --deform-force-poses 1 \
    "${QWEN_ARGS[@]}" "$@" $( [[ $HAS_STEPS -eq 0 ]] && echo "${DEFAULT_STEPS[@]}" )
