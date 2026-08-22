#!/usr/bin/env bash

export OVOW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[[ -f "$OVOW_ROOT/.env" ]] && set -a && source "$OVOW_ROOT/.env" && set +a

export ENGINE_DIR="${ENGINE_DIR:-$OVOW_ROOT/engine}"
export THIRD_PARTY_DIR="${THIRD_PARTY_DIR:-$OVOW_ROOT/third_party}"
export MOTION324_DIR="${MOTION324_DIR:-$THIRD_PARTY_DIR/Motion324}"
export SAM3_DIR="${SAM3_DIR:-$THIRD_PARTY_DIR/sam3}"
export ROMAV2_DIR="${ROMAV2_DIR:-$THIRD_PARTY_DIR/RoMaV2}"
export MASKING_DIR="${MASKING_DIR:-$OVOW_ROOT/masking}"

export CKPTS="${CKPTS:-$OVOW_ROOT/ckpts}"
export OVOW_OUTPUTS="${OVOW_OUTPUTS:-$OVOW_ROOT/outputs}"
export DATA_VIDEO="${DATA_VIDEO:-$OVOW_ROOT/examples/videos}"
export DATA_IMAGE="${DATA_IMAGE:-$OVOW_ROOT/examples/images}"
_DEFAULT_TORCH_HOME="$OVOW_ROOT/cache/torch"
if [[ -d "$OVOW_ROOT/../../../cache/torch" ]]; then
  _DEFAULT_TORCH_HOME="$(cd "$OVOW_ROOT/../../../cache/torch" && pwd)"
fi
export TORCH_HOME="${TORCH_HOME:-$_DEFAULT_TORCH_HOME}"
unset _DEFAULT_TORCH_HOME

export OPG_PY="${OPG_PY:-python}"
export SAM3_PY="${SAM3_PY:-python}"
export MOTION_PY="${MOTION_PY:-python}"
export FLUX_PY="${FLUX_PY:-python}"
export HDR_PY="${HDR_PY:-python}"
export QWEN_PY="${QWEN_PY:-$OPG_PY}"
export ROMAV2_PY="${ROMAV2_PY:-$OPG_PY}"

export APIKEY_FILE="${APIKEY_FILE:-}"
export SAM3_CKPT="${SAM3_CKPT:-$CKPTS/sam3/sam3.pt}"
export HY3DGEN_MODELS="${HY3DGEN_MODELS:-$CKPTS/hy3dgen}"

export BLENDER_BIN="${BLENDER_BIN:-blender}"
export BLENDER_LIB="${BLENDER_LIB:-}"

if [[ -n "${OPG_SERVER_QUEUE:-}" ]]; then export OPG_SERVER_QUEUE; fi
if [[ -n "${SAM3_SERVER_QUEUE:-}" ]]; then export SAM3_SERVER_QUEUE; fi

export OPG_MATCHER="${OPG_MATCHER:-romav2}"
export OPG_SCALE_REFINE_ITERS="${OPG_SCALE_REFINE_ITERS:-0}"
export OPG_ROMAV2_INPROC="${OPG_ROMAV2_INPROC:-1}"
export OPG_FP_RESIDENT="${OPG_FP_RESIDENT:-1}"
export DEFORM_BACKEND="${DEFORM_BACKEND:-motion324}"
export OVOW_GPU="${OVOW_GPU:-0}"

ovow_api_key() {
  if [[ -n "${DASHSCOPE_API_KEY:-}" ]]; then echo "$DASHSCOPE_API_KEY";
  elif [[ -n "$APIKEY_FILE" && -f "$APIKEY_FILE" ]]; then grep -oE 'sk-[A-Za-z0-9]+' "$APIKEY_FILE" | head -1; fi
}
