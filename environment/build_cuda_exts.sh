#!/usr/bin/env bash
# OVOW — 在已建好的 opg conda 环境里编译/安装 CUDA 扩展。
# 与上游 OnePoseviaGen engine/setup.sh 对齐:CORE 是默认(legacy backbone)所需的最小集;
# TRELLIS2 一组仅当用 `--recon-backbone trellis2`(非默认)时才需要。
# 前提:conda activate ovow-opg 且已装好对齐 CUDA 的 torch;需 nvcc + 能访问 github。
# 用法: bash environment/build_cuda_exts.sh [--trellis2]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="${TMP:-/tmp/ovow_exts}"; mkdir -p "$TMP"
WANT_TRELLIS2=0; [[ "${1:-}" == "--trellis2" ]] && WANT_TRELLIS2=1
PI() { echo; echo ">>> $*"; "$@"; }

command -v nvcc >/dev/null 2>&1 || echo "[warn] 未找到 nvcc;CUDA 扩展需 CUDA Toolkit 才能编译"

# ===== CORE(默认 legacy backbone;对齐上游 engine/setup.sh)=====
conda install -c conda-forge eigen=3.4.0 -y || echo "[warn] eigen 安装失败(FoundationPose 编译需要)"
PI pip install flash-attn --no-build-isolation
PI pip install --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git
PI pip install git+https://github.com/JeffreyXiang/diffoctreerast.git
PI pip install git+https://github.com/EasternJournalist/utils3d.git
[ -d "$TMP/mip-splatting" ] || git clone https://github.com/autonomousvision/mip-splatting.git "$TMP/mip-splatting"
PI pip install "$TMP/mip-splatting/submodules/diff-gaussian-rasterization/"
PI pip install "$TMP/mip-splatting/submodules/simple-knn/"
# FoundationPose CUDA 扩展
( cd "$HERE/engine/oneposeviagen/fpose/fpose" && \
  CMAKE_PREFIX_PATH="$CONDA_PREFIX/lib/python3.11/site-packages/pybind11/share/cmake/pybind11" bash build_all_conda.sh ) \
  || echo "[warn] FoundationPose build_all_conda.sh 失败,见该目录日志"

# ===== OPTIONAL:TRELLIS2 backbone(--recon-backbone trellis2 才需要)=====
if [[ "$WANT_TRELLIS2" -eq 1 ]]; then
  echo; echo "=== 安装 TRELLIS2 扩展(CuMesh / nvdiffrec / o-voxel)==="
  PI pip install --no-build-isolation git+https://github.com/JeffreyXiang/CuMesh.git
  [ -d "$TMP/nvdiffrec" ] || git clone -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git "$TMP/nvdiffrec"
  PI pip install --no-build-isolation "$TMP/nvdiffrec"          # 模块名 nvdiffrec_render
  PI pip install --no-build-isolation -e "$HERE/engine/oneposeviagen/TRELLIS2/o-voxel"
  echo "flexgemm/nvdiffrast 见 microsoft/TRELLIS.2 setup.sh(--flexgemm --nvdiffrast)"
else
  echo; echo "(跳过 TRELLIS2 扩展;默认 legacy backbone 不需要。需要时加 --trellis2)"
fi

echo; echo "=== CUDA 扩展安装完成(失败项见上方 [warn];多为 CUDA 版本未对齐)==="
