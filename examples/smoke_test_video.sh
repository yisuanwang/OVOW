#!/usr/bin/env bash
# OVOW 冒烟测试(视频):对随包的 examples/videos/ 素材跑完整 4D 链路
#   1 2 3 4 5 6 7 8 10 13 14 17 18 —— 含 deform(step4 需要 motion 环境 + Motion324 权重)。
# 这是完整链路的端到端验证,约 19-22min;只想快速确认安装可用请先跑 examples/smoke_test.sh。
#
# 用法: bash examples/smoke_test_video.sh [视频路径]
#       不传则用 examples/videos/instance_000008.mp4(768x768 / 108 帧 / 4.5s,最省时)。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/configs/paths.sh"
source "$HERE/examples/_common.sh"

VIDEO="${1:-$HERE/examples/videos/instance_000008.mp4}"
OUT="$HERE/outputs/smoke_video"

[[ -f "$VIDEO" ]] || { echo "ERROR: video not found: $VIDEO" >&2; exit 1; }
NAME="$(basename "${VIDEO%.*}")"

ovow_preflight 1 || exit 1

echo "=== OVOW smoke test (video): $VIDEO ==="
bash "$HERE/scripts/run_video.sh" --name "$NAME" --video "$VIDEO" --out "$OUT"
rc=$?

if [[ $rc -ne 0 ]]; then
  echo "=== 失败(exit $rc):按上方日志定位;常见问题见 README「故障排查」 ==="
  exit $rc
fi

ovow_verify_artifacts "$OUT" mp4 || exit 1
echo "=== 完成:产物在 $OUT/ws/${NAME}_<时间戳>/ ==="
