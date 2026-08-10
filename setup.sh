#!/usr/bin/env bash
# OVOW — 一键安装:占位符路径本机化(configure.sh)+ conda 环境提示
# 用法: bash setup.sh [--skip-envs] [--skip-configure]
# 完成后再跑 download_ckpts.sh 下载权重(~55GB),仅供非商业研究用途。
#
# 组件分发方式:engine/ 与 third_party/{Motion324,sam3,RoMaV2} 已 vendor 进本仓库
# (占位符路径形式),clone 即得;仅供非商业研究用途,各自 LICENSE 已保留
# (见 THIRD_PARTY.md / NOTICE)。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SKIP_ENVS=0; SKIP_CONFIGURE=0
for a in "$@"; do
  case "$a" in
    --skip-envs) SKIP_ENVS=1;;
    --skip-configure|--skip-fetch) SKIP_CONFIGURE=1;;   # --skip-fetch 为旧名,兼容
  esac
done

if [[ "$SKIP_CONFIGURE" -eq 0 ]]; then
  echo "[configure] 把 vendor 代码里的占位符(@TOKEN@)展开成本机路径(取自 .env / configs/paths.sh)"
  bash "$HERE/configure.sh"
fi

# conda 环境提醒(三个;若还没建,用一键脚本)
if [[ "$SKIP_ENVS" -eq 0 ]]; then
  for e in opg sam3 motion; do
    echo "[env] ovow-$e:若未建 → bash environment/create_envs.sh $e(详见 environment/README.md)"
  done
fi

echo "=== setup 完成。下一步:bash download_ckpts.sh ==="
