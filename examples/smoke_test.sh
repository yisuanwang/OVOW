#!/usr/bin/env bash
# OVOW 冒烟测试:对 demo 图跑最短链路,确认安装可用(不跑 deform)。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/configs/paths.sh"
IMG="$HERE/examples/images/desk_banana.png"

# ---- 预检:提前给出可读的失败原因,而不是跑到一半才挂 ----
fail=0
if [[ "${QWEN_BACKEND:-api}" == "api" && -z "$(ovow_api_key)" ]]; then
  echo "[预检失败] step1 需要 Qwen 标注:在 .env 里填 DASHSCOPE_API_KEY(或 APIKEY_FILE),"
  echo "           或设 QWEN_BACKEND=\"local\" 走本地 Qwen3-VL(见 docs/REPRODUCE.md 第 2 步)。"
  fail=1
fi
if ! command -v "$BLENDER_BIN" >/dev/null 2>&1 && [[ ! -x "$BLENDER_BIN" ]]; then
  echo "[预检失败] 找不到 blender(step 14/17/18 需要):装 blender 或在 .env 设 BLENDER_BIN。"
  fail=1
fi
for v in OPG_PY SAM3_PY; do
  if [[ ! -x "${!v}" ]]; then
    echo "[预检失败] $v=${!v} 不是可执行的 python:确认 conda 环境已建好且 .env 填的是真实路径。"
    fail=1
  fi
done
if [[ ! -f "${SAM3_CKPT}" ]]; then
  echo "[预检失败] SAM3 权重缺失:$SAM3_CKPT(先跑 bash download_ckpts.sh,gated 仓库需 HF 登录)。"
  fail=1
fi
[[ "$fail" == "0" ]] || exit 1

echo "=== OVOW smoke test: $IMG ==="
bash "$HERE/scripts/run_image.sh" --image "$IMG" --out "$HERE/outputs/smoke" 1 2 6 7 14 17 18
rc=$?
if [[ $rc -eq 0 ]]; then
  echo "=== 完成:产物在 $HERE/outputs/smoke/(单图链路的运行目录为 image_pipeline_<时间戳>/desk_banana/)==="
else
  echo "=== 失败(exit $rc):按上方日志定位;常见问题见 docs/architecture.md「故障排查」 ==="
fi
exit $rc
