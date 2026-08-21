#!/usr/bin/env bash
#
# 方便批量运行 batch_scene_pipeline.py 的包装脚本。
# 用法：
#   ./run_batch_scenes.sh [CONFIG_JSON] [SCENE_SPEC]
# 例如：
#   ./run_batch_scenes.sh config/batch_config_example.json 1-3,5
#./run_batch_scenes.sh config/batch_config_example_da3.json 1-3,5

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CONFIG_PATH="${1:-${SCRIPT_DIR}/config/batch_config_example.json}"
SCENE_SPEC="${2:-1}"

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "配置文件不存在：${CONFIG_PATH}" >&2
  exit 1
fi

cd "${SCRIPT_DIR}"
python batch_scene_pipeline.py --config "${CONFIG_PATH}" --scenes "${SCENE_SPEC}"