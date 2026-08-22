#!/usr/bin/env bash
set -uo pipefail

REPO="@ENGINE_DIR@"
VIDEO_ROOT="@DATA_VIDEO@"
APIKEY_FILE="@APIKEY_FILE@"
PIPELINE="$REPO/run_steps_scene_pipeline.sh"

VIDEOS_ARG=""
GPUS_ARG=""
STEPS="1 2 3 4 5 6 7 8 10 17 18"
RECON_BACKBONE="uplegacy"
DRY_RUN="0"
FREE_MEM_MB="20000"

usage() { sed -n '2,30p' "$0"; exit 0; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --videos) VIDEOS_ARG="$2"; shift 2 ;;
    --gpus) GPUS_ARG="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --recon-backbone) RECON_BACKBONE="$2"; shift 2 ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage ;;
    *) echo "未知参数: $1" >&2; exit 1 ;;
  esac
done

declare -a VIDEOS=()
if [[ -n "$VIDEOS_ARG" ]]; then
  IFS=',' read -r -a raw <<< "$VIDEOS_ARG"
  for v in "${raw[@]}"; do
    v="${v##*/}"; v="${v%.mp4}"
    VIDEOS+=("$v")
  done
else
  for f in "$VIDEO_ROOT"/*.mp4; do
    [[ -e "$f" ]] || continue
    b="${f##*/}"; VIDEOS+=("${b%.mp4}")
  done
fi
[[ "${#VIDEOS[@]}" -gt 0 ]] || { echo "ERROR: 没有可跑的视频" >&2; exit 1; }

declare -a GPUS=()
if [[ -n "$GPUS_ARG" ]]; then
  IFS=',' read -r -a GPUS <<< "$GPUS_ARG"
else
  while IFS=',' read -r idx used; do
    idx="${idx// /}"; used="${used// /}"
    if [[ "$used" =~ ^[0-9]+$ ]] && (( used < FREE_MEM_MB )); then
      GPUS+=("$idx")
    fi
  done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null)
fi
[[ "${#GPUS[@]}" -gt 0 ]] || { echo "ERROR: 没有空闲 GPU（可用 --gpus 强制指定）" >&2; exit 1; }

KEY=""
[[ -f "$APIKEY_FILE" ]] && KEY="$(grep -oE 'sk-[A-Za-z0-9]+' "$APIKEY_FILE" | head -1)"

TS="$(date +%Y%m%d_%H%M%S)"
BATCH_LOG_DIR="$VIDEO_ROOT/_batch_logs/$TS"
mkdir -p "$BATCH_LOG_DIR"
SUMMARY="$BATCH_LOG_DIR/summary.tsv"
: > "$SUMMARY"

echo "=================================================================="
echo "批量视频调度  ($TS)"
echo "  视频 (${#VIDEOS[@]}): ${VIDEOS[*]}"
echo "  GPU  (${#GPUS[@]}): ${GPUS[*]}"
echo "  步骤: $STEPS    backbone: $RECON_BACKBONE"
echo "  env : OPG_MATCHER=romav2 OPG_SCALE_REFINE_ITERS=0 OPG_ROMAV2_INPROC=1 OPG_FP_RESIDENT=1"
echo "  日志: $BATCH_LOG_DIR"
echo "=================================================================="
if [[ "$DRY_RUN" == "1" ]]; then echo "[dry-run] 不执行。"; exit 0; fi
BATCH_T0=$(date +%s)

launch_one() {
  local video="$1" gpu="$2"
  local vpath="$VIDEO_ROOT/$video.mp4"
  local log="$BATCH_LOG_DIR/${video}.log"
  if [[ ! -f "$vpath" ]]; then
    echo "  [skip] $video: 找不到 $vpath" | tee -a "$SUMMARY"
    return 1
  fi
  echo "  [launch] $video -> GPU $gpu  (log: $log)  @ $(date '+%H:%M:%S')"
  local t0; t0=$(date +%s)
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    export OPG_MATCHER="romav2"
    export OPG_SCALE_REFINE_ITERS="0"
    export OPG_ROMAV2_INPROC="1"
    export OPG_FP_RESIDENT="1"
    [[ -n "$KEY" ]] && export DASHSCOPE_API_KEY="$KEY"
    bash "$PIPELINE" --name "$video" --video "$vpath" \
      --recon-backbone "$RECON_BACKBONE" \
      --deform-force-scale 1 --deform-force-poses 1 \
      $STEPS
  ) > "$log" 2>&1
  local rc=$?
  local dur=$(( $(date +%s) - t0 ))
  printf "%s\t%s\tGPU%s\t%dm%02ds\t%s\n" "$video" "$([[ $rc -eq 0 ]] && echo OK || echo FAIL\($rc\))" "$gpu" "$((dur/60))" "$((dur%60))" "$log" >> "$SUMMARY"
  echo "  [done] $video rc=$rc  耗时 $((dur/60))m$((dur%60))s"
  return $rc
}

declare -A SLOT_PID=()
qi=0
NV="${#VIDEOS[@]}"
while (( qi < NV )) || (( ${#SLOT_PID[@]} > 0 )); do
  for g in "${GPUS[@]}"; do
    (( qi < NV )) || break
    if [[ -z "${SLOT_PID[$g]:-}" ]]; then
      v="${VIDEOS[$qi]}"; qi=$((qi+1))
      launch_one "$v" "$g" &
      SLOT_PID[$g]=$!
    fi
  done
  sleep 5
  for g in "${!SLOT_PID[@]}"; do
    pid="${SLOT_PID[$g]}"
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null
      unset 'SLOT_PID[$g]'
    fi
  done
done

echo "=================================================================="
BATCH_DUR=$(( $(date +%s) - BATCH_T0 ))
echo "全部完成。总墙钟: $((BATCH_DUR/60))m$((BATCH_DUR%60))s （${#VIDEOS[@]} 视频 / ${#GPUS[@]} GPU 并行）"
echo "汇总（视频  状态  GPU  耗时  日志）:"
column -t -s $'\t' "$SUMMARY" 2>/dev/null || cat "$SUMMARY"
echo "汇总文件: $SUMMARY"
