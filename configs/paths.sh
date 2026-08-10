#!/usr/bin/env bash
# OVOW — 路径配置(可移植)。
# 默认所有依赖/权重装在 OVOW 仓库根下;机器相关项(conda python、API key、数据目录)走 .env。
# 用法:其他脚本 `source configs/paths.sh`。

export OVOW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 机器相关配置(从 .env 读,见 .env.example)
[[ -f "$OVOW_ROOT/.env" ]] && set -a && source "$OVOW_ROOT/.env" && set +a

# ---- 依赖位置(默认装在仓库根下;.env 可覆盖)----
export ENGINE_DIR="${ENGINE_DIR:-$OVOW_ROOT/engine}"               # OnePoseviaGen 引擎快照(setup 解压)
export THIRD_PARTY_DIR="${THIRD_PARTY_DIR:-$OVOW_ROOT/third_party}" # setup 拉取的上游
export MOTION324_DIR="${MOTION324_DIR:-$THIRD_PARTY_DIR/Motion324}"
export SAM3_DIR="${SAM3_DIR:-$THIRD_PARTY_DIR/sam3}"
export ROMAV2_DIR="${ROMAV2_DIR:-$THIRD_PARTY_DIR/RoMaV2}"
export MASKING_DIR="${MASKING_DIR:-$OVOW_ROOT/masking}"            # 救出的 qwen+SAM3 脚本

# ---- 数据 / 输出 / 权重 ----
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

# ---- conda 解释器(必须在 .env 设;给出占位以便报错友好)----
export OPG_PY="${OPG_PY:-python}"
export SAM3_PY="${SAM3_PY:-python}"
export MOTION_PY="${MOTION_PY:-python}"
export FLUX_PY="${FLUX_PY:-python}"
export HDR_PY="${HDR_PY:-python}"
export QWEN_PY="${QWEN_PY:-$OPG_PY}"
export ROMAV2_PY="${ROMAV2_PY:-$OPG_PY}"   # RoMaV2 scale-recovery 子进程(独立 torch2.8 env);默认复用 opg,进程内模式(OPG_ROMAV2_INPROC=1)用不到

# ---- 关键资源 ----
export APIKEY_FILE="${APIKEY_FILE:-}"
export SAM3_CKPT="${SAM3_CKPT:-$CKPTS/sam3/sam3.pt}"
export HY3DGEN_MODELS="${HY3DGEN_MODELS:-$CKPTS/hy3dgen}"

# ---- Blender(渲染/合成步骤;默认假设在 PATH 上)----
export BLENDER_BIN="${BLENDER_BIN:-blender}"
export BLENDER_LIB="${BLENDER_LIB:-}"   # 可选 LD_LIBRARY_PATH(便携版 blender 的 lib 目录)

# ---- 服务队列(不默认导出!)----
# 引擎的判据是"队列变量非空即走常驻 server 并等待响应(无存活检查)"。
# 单跑(run_image/run_video)应走进程内 → 这里保持未设置;
# 批处理(run_video_batch 等)自起 server 并自带队列;
# 手动起了 scripts/servers/ 的常驻服务、想让单跑复用时,再在 .env 或命令行导出:
#   export OPG_SERVER_QUEUE=/tmp/opg_server_main_q SAM3_SERVER_QUEUE=/tmp/sam3_server_q
if [[ -n "${OPG_SERVER_QUEUE:-}" ]]; then export OPG_SERVER_QUEUE; fi
if [[ -n "${SAM3_SERVER_QUEUE:-}" ]]; then export SAM3_SERVER_QUEUE; fi

# ---- 默认开关 ----
export OPG_MATCHER="${OPG_MATCHER:-romav2}"
export OPG_SCALE_REFINE_ITERS="${OPG_SCALE_REFINE_ITERS:-0}"
export OPG_ROMAV2_INPROC="${OPG_ROMAV2_INPROC:-1}"
export OPG_FP_RESIDENT="${OPG_FP_RESIDENT:-1}"
export DEFORM_BACKEND="${DEFORM_BACKEND:-motion324}"
export OVOW_GPU="${OVOW_GPU:-0}"

# 便捷:取 API key(优先 .env 的 DASHSCOPE_API_KEY,否则从 APIKEY_FILE 抓 sk-...)
ovow_api_key() {
  if [[ -n "${DASHSCOPE_API_KEY:-}" ]]; then echo "$DASHSCOPE_API_KEY";
  elif [[ -n "$APIKEY_FILE" && -f "$APIKEY_FILE" ]]; then grep -oE 'sk-[A-Za-z0-9]+' "$APIKEY_FILE" | head -1; fi
}
