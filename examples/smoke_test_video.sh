#!/usr/bin/env bash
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
