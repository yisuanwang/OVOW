#!/usr/bin/env bash
#
# 方便批量运行 batch_scene_pipeline_vedio.py 的包装脚本（真实视频 + 每帧 mask）。
# 用法：
#   ./run_batch_scenes_vedio.sh [CONFIG_JSON] [SCENE_SPEC]
# 例如：
#   ./run_batch_scenes_vedio.sh config/batch_video_config_example.json 4
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CONFIG_PATH="${1:-${SCRIPT_DIR}/config/batch_video_config_example.json}"
SCENE_SPEC="${2:-1}"

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "配置文件不存在：${CONFIG_PATH}" >&2
  exit 1
fi

cd "${SCRIPT_DIR}"
python batch_scene_pipeline_vedio.py --config "${CONFIG_PATH}" --scenes "${SCENE_SPEC}"

