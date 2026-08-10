#!/usr/bin/env bash
# 全链路批量(opg 模型常驻):起一次 opg-server → 逐视频跑完整 run_steps(step6/step8 走常驻服务) → 停。
# opg 重活(step6 静态重建 + step8 deform 位姿)与 sam3(step2)整批只载一次模型;
# qwen(API)/Motion324(step4)仍逐视频(它们加载占比小)。
#
#   bash run_fullpipe_batch.sh --videos input_eagle,input_kitchen [--gpu 7] \
#        [--out DIR] [--steps "1 2 3 4 5 6 7 8 10 13 14 17 18"]
#
# deform 走 Motion324:step4 逐视频跑 Motion324(独立 env,逐视频载);
#   SAM3 + opg(step6/step8 frame_track)走常驻服务、跨视频载一次。
set -uo pipefail
REPO="@ENGINE_DIR@"
VIDEO_ROOT="@DATA_VIDEO@"
APIKEY_FILE="@APIKEY_FILE@"
QUEUE="/tmp/opg_fullpipe_q"
CTL="$REPO/tools/model_server/opg_server_ctl.sh"

VIDEOS_ARG=""; VIDEO_DIR=""; GPU=7; STEPS="1 2 3 4 5 6 7 8 10 13 14 17 18"; OUT=""
while [[ $# -gt 0 ]]; do case "$1" in
  --videos) VIDEOS_ARG="$2"; shift 2;; --gpu) GPU="$2"; shift 2;;
  --video-dir) VIDEO_DIR="$2"; shift 2;;
  --out) OUT="$2"; shift 2;;
  --steps) STEPS="$2"; shift 2;; *) echo "未知参数: $1" >&2; exit 1;; esac; done
# --video-dir:扫整个文件夹下所有视频(mp4/mov/mkv/avi/webm),按文件名当 --videos
if [[ -n "$VIDEO_DIR" ]]; then
  [[ -d "$VIDEO_DIR" ]] || { echo "找不到 --video-dir: $VIDEO_DIR" >&2; exit 1; }
  VIDEO_ROOT="$VIDEO_DIR"
  mapfile -t _found < <(find "$VIDEO_DIR" -maxdepth 1 -type f \
    \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.mkv' -o -iname '*.avi' -o -iname '*.webm' \) \
    -printf '%f\n' | sed -E 's/\.[^.]+$//' | sort -u)
  [[ ${#_found[@]} -gt 0 ]] || { echo "$VIDEO_DIR 下没找到视频(mp4/mov/mkv/avi/webm)" >&2; exit 1; }
  VIDEOS_ARG="$(IFS=,; echo "${_found[*]}")"
  echo "[--video-dir] $VIDEO_DIR 发现 ${#_found[@]} 个视频: $VIDEOS_ARG"
fi
[[ -n "$VIDEOS_ARG" ]] || { echo "用法: $0 (--videos a,b,c | --video-dir DIR) [--gpu N] [--out DIR] [--steps ...]" >&2; exit 1; }
IFS=',' read -r -a VIDEOS <<< "$VIDEOS_ARG"
KEY=""; [[ -f "$APIKEY_FILE" ]] && KEY="$(grep -oE 'sk-[A-Za-z0-9]+' "$APIKEY_FILE" | head -1)"


# sam3-server:step2 masks 的 SAM3 常驻(跨视频零重载);queue 独立
SAM3_QUEUE="/tmp/sam3_fullpipe_q"
SAM3_CTL="@MASKING_DIR@/sam3_server_ctl.sh"

echo "=== 全链路批量(opg+sam3 常驻)| ${#VIDEOS[@]} 视频 | GPU $GPU | steps: $STEPS ==="
T0=$(date +%s)
# 1) 起一次 opg-server(opg 核心模型,整批零重载)
OPG_SERVER_QUEUE="$QUEUE" bash "$CTL" ensure --gpu "$GPU"
# 1b) 起一次 sam3-server(step2 SAM3 常驻;同 GPU,显存占用小)
SAM3_SERVER_QUEUE="$SAM3_QUEUE" bash "$SAM3_CTL" ensure --gpu "$GPU"

# 2) 逐视频:完整 run_steps,step2 走 sam3-server,step6/step8 走 opg-server(全程零重载)
declare -a SUMMARY=()
for v in "${VIDEOS[@]}"; do
  vpath=""
  for ext in mp4 mov mkv avi webm MP4 MOV MKV; do
    [[ -f "$VIDEO_ROOT/$v.$ext" ]] && { vpath="$VIDEO_ROOT/$v.$ext"; break; }
  done
  [[ -n "$vpath" ]] || { echo "[skip] $v 在 $VIDEO_ROOT 找不到视频文件"; SUMMARY+=("$v SKIP"); continue; }
  echo "----- 视频 $v 开始 $(date '+%H:%M:%S') -----"
  vt0=$(date +%s)
  CUDA_VISIBLE_DEVICES="$GPU" DASHSCOPE_API_KEY="$KEY" \
  OPG_SERVER_QUEUE="$QUEUE" SAM3_SERVER_QUEUE="$SAM3_QUEUE" \
  OPG_MATCHER=romav2 OPG_SCALE_REFINE_ITERS=0 OPG_ROMAV2_INPROC=1 OPG_FP_RESIDENT=1 \
    bash "$REPO/run_steps_scene_pipeline.sh" --name "$v" --video "$vpath" \
      ${OUT:+--out "$OUT"} \
      ${QWEN_BACKEND:+--qwen-backend "$QWEN_BACKEND"} \
      --recon-backbone uplegacy --new-workspace 1 \
      --deform-force-scale 1 --deform-force-poses 1 $STEPS \
    && rc=OK || rc="FAIL"
  dur=$(( $(date +%s) - vt0 ))
  echo "----- 视频 $v $rc 耗时 $((dur/60))m$((dur%60))s -----"
  SUMMARY+=("$v $rc $((dur/60))m$((dur%60))s")
done

# 3) 停服务
OPG_SERVER_QUEUE="$QUEUE" bash "$CTL" stop
SAM3_SERVER_QUEUE="$SAM3_QUEUE" bash "$SAM3_CTL" stop
TOTAL=$(( $(date +%s) - T0 ))
echo "=================================================="
echo "全链路批量完成,总墙钟 $((TOTAL/60))m$((TOTAL%60))s（opg + sam3 模型整批各只载一次）"
for s in "${SUMMARY[@]}"; do echo "  $s"; done
