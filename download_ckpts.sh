#!/usr/bin/env bash
# OVOW — 下载所有权重。仅供非商业研究用途(见 NOTICE / THIRD_PARTY.md)。
# 用法: bash download_ckpts.sh [目标根目录,默认 ./ckpts]
#   默认下载 ~55GB(默认 uplegacy 链路所需全部权重)。
#   OVOW_DL_TRELLIS2=1 bash download_ckpts.sh   # 另拉 TRELLIS 权重(仅 --recon-backbone trellis2 需要,+~20GB)
#
# 来源说明:引擎主权重来自引擎作者的 HF 仓库 ZhengGeng/OnePoseViaGen
# (与引擎自带 oneposeviagen/scripts/download_weights.py 一致,内含
# FoundationPose / Hi3DGen / Amodal3R / SpatialTrackerV2 / SAM2 等),其余为各组件官方来源。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DST="${1:-$ROOT/ckpts}"
mkdir -p "$DST"
echo "权重目标目录: $DST"

command -v huggingface-cli >/dev/null 2>&1 || { echo "需先: pip install -U 'huggingface_hub[cli]'"; exit 1; }
# 国内可设镜像加速:export HF_ENDPOINT=https://hf-mirror.com
HF_DL() { echo "[hf] $1 -> $2"; huggingface-cli download "$1" --local-dir "$2" "${@:3}"; }

cat <<'PLAN'
权重清单:
  [engine]  ZhengGeng/OnePoseViaGen      引擎主权重(FoundationPose / Hi3DGen / Amodal3R / SpatialTrackerV2 / SAM2 …)
  [3dgen]   Tencent-Hunyuan/Hunyuan3D-2  hy3dgen(~41G;Motion324 deform 网格用;许可含地域条款,见 THIRD_PARTY.md)
  [depth]   Ruicheng/moge-vitl           MoGe 深度
  [mask]    facebook/sam3                SAM 3(Gated 仓库,需先在 HF 同意条款并 huggingface-cli login)
  [deform]  River-Chen/Motion324         Motion324 ckpt(→ third_party/Motion324/experiments/checkpoints/)
  [scale]   RoMaV2                       无需下载:运行时自动从 GitHub release 拉取(torch.hub 缓存)
  [3dgen+]  microsoft/TRELLIS-*          仅 --recon-backbone trellis2 需要;OVOW_DL_TRELLIS2=1 才下载
PLAN

# ---- 引擎主权重(权威来源;含 FoundationPose 2023-10-28 / 2024-01-11 两组 ckpt)----
HF_DL ZhengGeng/OnePoseViaGen "$DST/OnePoseViaGen"

# 引擎运行时 cd 到 ENGINE_DIR 后按相对路径 checkpoints/OnePoseViaGen/ 加载 → 建软链
source "$ROOT/configs/paths.sh"
mkdir -p "$ENGINE_DIR/checkpoints"
if [[ ! -e "$ENGINE_DIR/checkpoints/OnePoseViaGen" ]]; then
  ln -s "$DST/OnePoseViaGen" "$ENGINE_DIR/checkpoints/OnePoseViaGen"
  echo "[link] $ENGINE_DIR/checkpoints/OnePoseViaGen -> $DST/OnePoseViaGen"
fi

# ---- 3D 生成(Motion324 deform 后端的 Hunyuan 网格/贴图)----
HF_DL Tencent-Hunyuan/Hunyuan3D-2 "$DST/hy3dgen"

# ---- 深度(引擎运行时 from_pretrained 也会自动拉,这里预取)----
HF_DL Ruicheng/moge-vitl "$DST/moge-vitl"

# ---- [mask] SAM 3(Meta;Gated 仓库,需先在 HF 同意条款并 huggingface-cli login)----
HF_DL facebook/sam3 "$DST/sam3" \
  || echo "[!] sam3 下载失败:确认已登录且接受 facebook/sam3 条款;或按 facebookresearch/sam3 release 手动放到 $DST/sam3/sam3.pt"
if [[ ! -f "$DST/sam3/sam3.pt" ]]; then
  found="$(find "$DST/sam3" -name '*.pt' -type f 2>/dev/null | head -1 || true)"
  [[ -n "$found" ]] && { echo "[sam3] 使用 $found -> $DST/sam3/sam3.pt"; ln -sf "$found" "$DST/sam3/sam3.pt"; } \
    || echo "[!] 未找到 sam3 .pt;SAM3_CKPT 期望 $DST/sam3/sam3.pt(见 configs/paths.sh)"
fi
# 兼容旧默认路径 $SAM3_DIR/checkpoints/sam3/sam3.pt(部分脚本默认从这里找)
mkdir -p "$SAM3_DIR/checkpoints/sam3"
[[ -e "$SAM3_DIR/checkpoints/sam3/sam3.pt" ]] || ln -s "$DST/sam3/sam3.pt" "$SAM3_DIR/checkpoints/sam3/sam3.pt"

# ---- [deform] Motion324 官方 ckpt(4D_from_video.sh 期望在 Motion324 树内)----
MOTION324_CKPT_DIR="${MOTION324_DIR:-$ROOT/third_party/Motion324}/experiments/checkpoints"
mkdir -p "$MOTION324_CKPT_DIR"
HF_DL River-Chen/Motion324 "$MOTION324_CKPT_DIR" --include 'ckpt_*.pt'

# ---- [scale] RoMaV2:无需手动下载 ----
echo "[romav2] 权重在首次运行时由 torch.hub 自动下载"
echo "         (https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt,缓存于 ~/.cache/torch/hub)"

# ---- [可选] TRELLIS(仅 --recon-backbone trellis2;默认 uplegacy 不需要)----
if [[ "${OVOW_DL_TRELLIS2:-0}" == "1" ]]; then
  HF_DL microsoft/TRELLIS-image-large "$DST/TRELLIS-image-large"
  HF_DL microsoft/TRELLIS.2-4B "$DST/TRELLIS.2-4B"
else
  echo "[skip] TRELLIS 权重(默认 uplegacy 骨干不需要;OVOW_DL_TRELLIS2=1 可拉取)"
fi

echo "=== 权重下载完成。默认 uplegacy 全链路所需权重已就绪。==="
echo "    CKPTS 目录:$DST(configs/paths.sh 默认即此;.env 可覆盖)。"
