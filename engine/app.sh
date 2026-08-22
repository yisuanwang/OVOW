export TORCH_HOME=@HOME@/.cache/torch
export GRADIO_FRPC_BINARY=@HOME@/.cache/huggingface/gradio/frpc/frpc_linux_amd64_v0.3
export HF_ENDPOINT=https://hf-mirror.com
export TORCH_CUDA_ARCH_LIST="9.0"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${OPG_GPU:-}" ]; then
  export CUDA_VISIBLE_DEVICES="${OPG_GPU}"
fi

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
  best_gpu="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -nr | head -n1 | cut -d, -f1 | xargs || true)"
  if [ -n "${best_gpu:-}" ]; then
    export CUDA_VISIBLE_DEVICES="${best_gpu}"
    echo "[System] Auto-selected CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
  fi
fi

ln -sf $(which ffmpeg) /usr/bin/ffmpeg
python app.py
