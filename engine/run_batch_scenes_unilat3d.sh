#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CONFIG_PATH="${1:-${SCRIPT_DIR}/config/batch_config_unilat_example.json}"
SCENE_SPEC="${2:-1}"

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "配置文件不存在：${CONFIG_PATH}" >&2
  exit 1
fi

cd "${SCRIPT_DIR}"
python batch_scene_pipeline_unilat3d.py --config "${CONFIG_PATH}" --scenes "${SCENE_SPEC}"
