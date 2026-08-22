#!/usr/bin/env bash


set -e

MODEL_ID="Qwen/Qwen3-VL-8B-Instruct"
TARGET_DIR=${1:-"./model/Qwen3-VL-8B-Instruct"}

echo "Model ID   : ${MODEL_ID}"
echo "Target dir : ${TARGET_DIR}"

mkdir -p "${TARGET_DIR}"

echo "[1/3] 安装 huggingface_hub CLI（如已安装会自动跳过）..."
if command -v uv >/dev/null 2>&1; then
  UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300} uv pip install -U "huggingface-hub==0.36.0" \
    -i https://pypi.tuna.tsinghua.edu.cn/simple
else
  python -m pip install -U "huggingface-hub==0.36.0" \
    -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

echo "[2/3] 配置 HF 镜像..."
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_ENABLE_HF_TRANSFER=1

echo "HF_ENDPOINT: ${HF_ENDPOINT}"
echo "[3/3] 开始下载模型到 ${TARGET_DIR} ..."

huggingface-cli download "${MODEL_ID}" \
  --local-dir "${TARGET_DIR}" \
  --local-dir-use-symlinks False \
  --resume-download

echo "完成！模型已保存到: ${TARGET_DIR}"
