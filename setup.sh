#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SKIP_ENVS=0; SKIP_CONFIGURE=0
for a in "$@"; do
  case "$a" in
    --skip-envs) SKIP_ENVS=1;;
    --skip-configure|--skip-fetch) SKIP_CONFIGURE=1;;
  esac
done

if [[ "$SKIP_CONFIGURE" -eq 0 ]]; then
  echo "[configure] 把 vendor 代码里的占位符(@TOKEN@)展开成本机路径(取自 .env / configs/paths.sh)"
  bash "$HERE/configure.sh"
fi

if [[ "$SKIP_ENVS" -eq 0 ]]; then
  for e in opg sam3 motion; do
    echo "[env] ovow-$e:若未建 → bash environment/create_envs.sh $e(详见 environment/README.md)"
  done
fi

echo "=== setup 完成。下一步:bash download_ckpts.sh ==="
