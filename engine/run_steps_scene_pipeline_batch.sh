#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PIPELINE_SCRIPT="${SCRIPT_DIR}/run_steps_scene_pipeline.sh"
VIDEO_ROOT="@DATA_VIDEO@"
OUT_ROOT=""
RUN_DIR_ROOT=""

SCENE_START=31
SCENE_END=40
STEPS_RAW="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 17 18"

SCENE_CONTINUE_ON_ERROR=0
BATCH_STOP_ON_FAIL=0
DRY_RUN=0

# Legacy single-gpu mode (applies when --gpus is not set)
GPU_MODE="inherit" # inherit|set|none
GPU_VALUE=""

# Multi-gpu scheduler mode
GPU_LIST_RAW=""
MAX_PER_GPU=1

PIPELINE_EXTRA_ARGS=()
STEPS=()
CMD=()
VIDEO_LOOKUP_NOTES=()

usage() {
  cat <<'USAGE'
Usage:
  bash run_steps_scene_pipeline_batch.sh [batch-options] [-- pipeline-options...]

Batch options:
  --scene-start N           First scene id (default: 31)
  --scene-end N             Last scene id (default: 40)
  --steps "LIST"            Steps to run, e.g. "1 2 3" or "17,18"
  --video-root DIR          Video root (default: @DATA_VIDEO@)
  --out DIR                 Pass --out DIR to per-scene pipeline
  --run-dir-root DIR        Pass --run-dir DIR/v{scene_id} to per-scene pipeline
  --scene-continue 0|1      Per-scene --continue-on-error value (default: 0)
  --batch-stop-on-fail 0|1  Stop launching new scenes after first failed scene (default: 0)
  --dry-run                 Print planned commands without executing
  -h, --help                Show this help

GPU options (choose one mode):
  --gpu ID|none             Legacy single-gpu mode for all scenes
  --gpus LIST               Multi-gpu mode, e.g. "0,1,2,3" or "0 1 2 3"
  --max-per-gpu N           Max concurrent scenes per GPU in multi-gpu mode (default: 1)

Pipeline options:
  Put extra options after '--'. They are forwarded to run_steps_scene_pipeline.sh.
  Example:
    bash run_steps_scene_pipeline_batch.sh --gpus "0,1,2,3" --max-per-gpu 2 -- --lock-static-mode off

Examples:
  bash run_steps_scene_pipeline_batch.sh
  bash run_steps_scene_pipeline_batch.sh --steps "17 18" --gpu 1
  bash run_steps_scene_pipeline_batch.sh --gpus "0,1,2,3,4,5,6,7" --max-per-gpu 2
USAGE
}

is_int() {
  [[ "${1:-}" =~ ^-?[0-9]+$ ]]
}

is_bool01() {
  [[ "${1:-}" == "0" || "${1:-}" == "1" ]]
}

parse_steps() {
  local raw="$1"
  raw="${raw//,/ }"
  read -r -a STEPS <<<"$raw"
  if [[ "${#STEPS[@]}" -eq 0 ]]; then
    echo "ERROR: no valid steps were provided." >&2
    exit 1
  fi
}

parse_gpu_list() {
  local raw="$1"
  local cleaned
  cleaned="${raw//,/ }"
  read -r -a GPU_IDS <<<"$cleaned"
  if [[ "${#GPU_IDS[@]}" -eq 0 ]]; then
    echo "ERROR: --gpus is empty." >&2
    exit 1
  fi

  declare -A seen=()
  local g
  for g in "${GPU_IDS[@]}"; do
    if ! is_int "$g" || [[ "$g" -lt 0 ]]; then
      echo "ERROR: invalid gpu id in --gpus: '$g'." >&2
      exit 1
    fi
    if [[ -n "${seen[$g]:-}" ]]; then
      echo "ERROR: duplicate gpu id in --gpus: '$g'." >&2
      exit 1
    fi
    seen[$g]=1
  done
}

resolve_scene_video() {
  local scene_id="$1"
  local scene_tag="v${scene_id}"
  local scene_dir="${VIDEO_ROOT}/scene${scene_id}"
  local preferred="${scene_dir}/${scene_tag}.mp4"
  local -a candidates=()
  local video=""

  if [[ ! -d "$scene_dir" ]]; then
    printf '%s\n' ""
    return 0
  fi

  if [[ -f "$preferred" ]]; then
    printf '%s\n' "$preferred"
    return 0
  fi

  mapfile -t candidates < <(
    find "$scene_dir" -maxdepth 1 -type f \
      \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.mkv' -o -iname '*.avi' \) \
      | sort
  )
  if [[ "${#candidates[@]}" -eq 0 ]]; then
    printf '%s\n' ""
    return 0
  fi

  video="${candidates[0]}"
  if [[ "${#candidates[@]}" -gt 1 ]]; then
    VIDEO_LOOKUP_NOTES+=(
      "scene${scene_id}: found ${#candidates[@]} videos, using first: $(basename "$video")"
    )
  fi
  printf '%s\n' "$video"
}

build_scene_cmd() {
  local name="$1"
  local video="$2"
  CMD=(
    bash "$PIPELINE_SCRIPT"
    --name "$name"
    --video "$video"
    --continue-on-error "$SCENE_CONTINUE_ON_ERROR"
  )
  if [[ -n "$OUT_ROOT" ]]; then
    CMD+=(--out "$OUT_ROOT")
  fi
  if [[ -n "$RUN_DIR_ROOT" ]]; then
    CMD+=(--run-dir "${RUN_DIR_ROOT}/${name}")
  fi
  if [[ "${#PIPELINE_EXTRA_ARGS[@]}" -gt 0 ]]; then
    CMD+=("${PIPELINE_EXTRA_ARGS[@]}")
  fi
  CMD+=("${STEPS[@]}")
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scene-start)
      SCENE_START="$2"
      shift 2
      ;;
    --scene-end)
      SCENE_END="$2"
      shift 2
      ;;
    --steps)
      STEPS_RAW="$2"
      shift 2
      ;;
    --video-root)
      VIDEO_ROOT="$2"
      shift 2
      ;;
    --out)
      OUT_ROOT="$2"
      shift 2
      ;;
    --run-dir-root)
      RUN_DIR_ROOT="$2"
      shift 2
      ;;
    --scene-continue)
      SCENE_CONTINUE_ON_ERROR="$2"
      shift 2
      ;;
    --batch-stop-on-fail)
      BATCH_STOP_ON_FAIL="$2"
      shift 2
      ;;
    --gpu)
      if [[ "$2" == "none" ]]; then
        GPU_MODE="none"
        GPU_VALUE=""
      else
        GPU_MODE="set"
        GPU_VALUE="$2"
      fi
      shift 2
      ;;
    --gpus|--gpu-list)
      GPU_LIST_RAW="$2"
      shift 2
      ;;
    --max-per-gpu)
      MAX_PER_GPU="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      PIPELINE_EXTRA_ARGS=("$@")
      break
      ;;
    *)
      echo "ERROR: unknown option '$1'" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ ! -f "$PIPELINE_SCRIPT" ]]; then
  echo "ERROR: pipeline script not found: $PIPELINE_SCRIPT" >&2
  exit 1
fi

if ! is_int "$SCENE_START" || ! is_int "$SCENE_END"; then
  echo "ERROR: --scene-start/--scene-end must be integers." >&2
  exit 1
fi
if [[ "$SCENE_START" -le 0 || "$SCENE_END" -le 0 || "$SCENE_START" -gt "$SCENE_END" ]]; then
  echo "ERROR: invalid scene range: ${SCENE_START}..${SCENE_END}" >&2
  exit 1
fi

if ! is_bool01 "$SCENE_CONTINUE_ON_ERROR"; then
  echo "ERROR: --scene-continue must be 0 or 1." >&2
  exit 1
fi
if ! is_bool01 "$BATCH_STOP_ON_FAIL"; then
  echo "ERROR: --batch-stop-on-fail must be 0 or 1." >&2
  exit 1
fi

parse_steps "$STEPS_RAW"

MULTI_GPU_MODE=0
GPU_IDS=()
if [[ -n "$GPU_LIST_RAW" ]]; then
  parse_gpu_list "$GPU_LIST_RAW"
  MULTI_GPU_MODE=1
fi

if ! is_int "$MAX_PER_GPU" || [[ "$MAX_PER_GPU" -le 0 ]]; then
  echo "ERROR: --max-per-gpu must be an integer > 0." >&2
  exit 1
fi

if [[ "$MULTI_GPU_MODE" == "1" && "$GPU_MODE" != "inherit" ]]; then
  echo "[Warn] Both --gpus and --gpu were set. Ignoring --gpu and using --gpus scheduler."
fi

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="@OVOW_OUTPUTS@/batch_logs_scene_${SCENE_START}_${SCENE_END}_${TIMESTAMP}"
mkdir -p "$LOG_DIR"

declare -a OK_SCENES=()
declare -a FAILED_SCENES=()
declare -a MISSING_SCENES=()
declare -a SKIPPED_SCENES=()

declare -a PENDING_TAGS=()
declare -a PENDING_NAMES=()
declare -a PENDING_VIDEOS=()

for sid in $(seq "$SCENE_START" "$SCENE_END"); do
  scene_tag="v${sid}"
  video="$(resolve_scene_video "$sid")"
  if [[ ! -f "$video" ]]; then
    MISSING_SCENES+=("$scene_tag")
    continue
  fi
  scene_name="$(basename "$video")"
  scene_name="${scene_name%.*}"
  PENDING_TAGS+=("$scene_tag")
  PENDING_NAMES+=("$scene_name")
  PENDING_VIDEOS+=("$video")
done

echo "[Batch] scene range: ${SCENE_START}-${SCENE_END}"
echo "[Batch] steps: ${STEPS[*]}"
echo "[Batch] video root: ${VIDEO_ROOT}"
echo "[Batch] log dir: ${LOG_DIR}"
echo "[Batch] scene continue-on-error: ${SCENE_CONTINUE_ON_ERROR}"
if [[ -n "$OUT_ROOT" ]]; then
  echo "[Batch] out root: ${OUT_ROOT}"
fi
if [[ -n "$RUN_DIR_ROOT" ]]; then
  echo "[Batch] run-dir root: ${RUN_DIR_ROOT}"
fi
if [[ "$MULTI_GPU_MODE" == "1" ]]; then
  echo "[Batch] mode: multi-gpu scheduler"
  echo "[Batch] gpus: ${GPU_IDS[*]}"
  echo "[Batch] max-per-gpu: ${MAX_PER_GPU}"
else
  echo "[Batch] mode: single-gpu/sequential"
  if [[ "$GPU_MODE" == "set" ]]; then
    echo "[Batch] CUDA_VISIBLE_DEVICES=${GPU_VALUE}"
  elif [[ "$GPU_MODE" == "none" ]]; then
    echo "[Batch] CUDA_VISIBLE_DEVICES will be unset"
  fi
fi
if [[ "${#PIPELINE_EXTRA_ARGS[@]}" -gt 0 ]]; then
  echo "[Batch] forwarded pipeline args: ${PIPELINE_EXTRA_ARGS[*]}"
fi
if [[ "${#MISSING_SCENES[@]}" -gt 0 ]]; then
  echo "[Batch] missing scenes: ${MISSING_SCENES[*]}"
fi
if [[ "${#VIDEO_LOOKUP_NOTES[@]}" -gt 0 ]]; then
  echo "[Batch] lookup notes:"
  for note in "${VIDEO_LOOKUP_NOTES[@]}"; do
    echo "  - $note"
  done
fi

run_scene_sync() {
  local scene_tag="$1"
  local scene_name="$2"
  local video="$3"
  local log_file="$4"
  local gpu="$5"

  build_scene_cmd "$scene_name" "$video"
  {
    if [[ -n "$gpu" ]]; then
      printf '[%s] name=%s gpu=%s command:' "$scene_tag" "$scene_name" "$gpu"
    else
      printf '[%s] name=%s command:' "$scene_tag" "$scene_name"
    fi
    printf ' %q' "${CMD[@]}"
    printf '\n'
  } | tee "$log_file"

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[${scene_tag}] dry-run only" | tee -a "$log_file"
    OK_SCENES+=("$scene_tag")
    return 0
  fi

  local rc
  set +e
  if [[ -n "$gpu" ]]; then
    CUDA_VISIBLE_DEVICES="$gpu" "${CMD[@]}" >>"$log_file" 2>&1
    rc=$?
  elif [[ "$GPU_MODE" == "set" ]]; then
    CUDA_VISIBLE_DEVICES="$GPU_VALUE" "${CMD[@]}" >>"$log_file" 2>&1
    rc=$?
  elif [[ "$GPU_MODE" == "none" ]]; then
    env -u CUDA_VISIBLE_DEVICES "${CMD[@]}" >>"$log_file" 2>&1
    rc=$?
  else
    "${CMD[@]}" >>"$log_file" 2>&1
    rc=$?
  fi
  set -e

  if [[ "$rc" -eq 0 ]]; then
    if [[ -n "$gpu" ]]; then
      echo "[${scene_tag}] OK (name=${scene_name}, gpu=${gpu})"
    else
      echo "[${scene_tag}] OK (name=${scene_name})"
    fi
    OK_SCENES+=("$scene_tag")
    return 0
  fi

  if [[ -n "$gpu" ]]; then
    echo "[${scene_tag}] FAIL rc=${rc} (name=${scene_name}, gpu=${gpu}, log: ${log_file})"
  else
    echo "[${scene_tag}] FAIL rc=${rc} (name=${scene_name}, log: ${log_file})"
  fi
  FAILED_SCENES+=("$scene_tag")
  return 1
}

if [[ "$MULTI_GPU_MODE" == "0" ]]; then
  STOP_LAUNCH=0
  for i in "${!PENDING_TAGS[@]}"; do
    scene_tag="${PENDING_TAGS[$i]}"
    scene_name="${PENDING_NAMES[$i]}"
    video="${PENDING_VIDEOS[$i]}"
    log_file="${LOG_DIR}/${scene_tag}.log"
    echo
    echo "==== [${scene_tag}] start ===="
    echo "[${scene_tag}] video: ${video}"
    echo "[${scene_tag}] name: ${scene_name}"

    if ! run_scene_sync "$scene_tag" "$scene_name" "$video" "$log_file" ""; then
      if [[ "$BATCH_STOP_ON_FAIL" == "1" ]]; then
        STOP_LAUNCH=1
        for ((j=i+1; j<${#PENDING_TAGS[@]}; j++)); do
          SKIPPED_SCENES+=("${PENDING_TAGS[$j]}")
        done
        echo "[Batch] stop on first failure."
        break
      fi
    fi
  done
else
  if [[ "${#PENDING_TAGS[@]}" -eq 0 ]]; then
    :
  elif [[ "$DRY_RUN" == "1" ]]; then
    # Dry-run planning: even assignment by launched-count, without runtime constraints.
    declare -A gpu_launch_count=()
    for g in "${GPU_IDS[@]}"; do
      gpu_launch_count[$g]=0
    done
    rr_idx=0
    for i in "${!PENDING_TAGS[@]}"; do
      scene_tag="${PENDING_TAGS[$i]}"
      scene_name="${PENDING_NAMES[$i]}"
      video="${PENDING_VIDEOS[$i]}"
      best_gpu=""
      best_idx=-1
      best_count=0
      for ((k=0; k<${#GPU_IDS[@]}; k++)); do
        idx=$(( (rr_idx + k) % ${#GPU_IDS[@]} ))
        g="${GPU_IDS[$idx]}"
        c="${gpu_launch_count[$g]}"
        if [[ -z "$best_gpu" ]] || (( c < best_count )); then
          best_gpu="$g"
          best_idx="$idx"
          best_count="$c"
        fi
      done
      rr_idx=$(( (best_idx + 1) % ${#GPU_IDS[@]} ))
      gpu_launch_count[$best_gpu]=$((gpu_launch_count[$best_gpu] + 1))
      log_file="${LOG_DIR}/${scene_tag}.log"
      echo
      echo "==== [${scene_tag}] plan ===="
      echo "[${scene_tag}] video: ${video}"
      echo "[${scene_tag}] name: ${scene_name}"
      run_scene_sync "$scene_tag" "$scene_name" "$video" "$log_file" "$best_gpu"
    done
  else
    declare -A GPU_RUNNING=()
    declare -A GPU_LAUNCHED=()
    declare -A PID_TO_GPU=()
    declare -A PID_TO_TAG=()
    declare -A PID_TO_NAME=()
    declare -A PID_TO_LOG=()
    declare -a RUNNING_PIDS=()

    for g in "${GPU_IDS[@]}"; do
      GPU_RUNNING[$g]=0
      GPU_LAUNCHED[$g]=0
    done

    GPU_RR_INDEX=0
    NEXT_SCENE_INDEX=0
    STOP_LAUNCH=0

    pick_next_gpu() {
      local n="${#GPU_IDS[@]}"
      local best_gpu=""
      local best_idx=-1
      local best_launch=0
      local k idx g run launched
      for ((k=0; k<n; k++)); do
        idx=$(( (GPU_RR_INDEX + k) % n ))
        g="${GPU_IDS[$idx]}"
        run="${GPU_RUNNING[$g]}"
        if (( run >= MAX_PER_GPU )); then
          continue
        fi
        launched="${GPU_LAUNCHED[$g]}"
        if [[ -z "$best_gpu" ]] || (( launched < best_launch )); then
          best_gpu="$g"
          best_idx="$idx"
          best_launch="$launched"
        fi
      done
      if [[ -z "$best_gpu" ]]; then
        return 1
      fi
      GPU_RR_INDEX=$(( (best_idx + 1) % n ))
      printf '%s\n' "$best_gpu"
      return 0
    }

    launch_scene_async() {
      local scene_index="$1"
      local gpu="$2"
      local scene_tag="${PENDING_TAGS[$scene_index]}"
      local scene_name="${PENDING_NAMES[$scene_index]}"
      local video="${PENDING_VIDEOS[$scene_index]}"
      local log_file="${LOG_DIR}/${scene_tag}.log"

      build_scene_cmd "$scene_name" "$video"
      {
        printf '[%s] name=%s gpu=%s command:' "$scene_tag" "$scene_name" "$gpu"
        printf ' %q' "${CMD[@]}"
        printf '\n'
      } | tee "$log_file"

      CUDA_VISIBLE_DEVICES="$gpu" "${CMD[@]}" >>"$log_file" 2>&1 &
      local pid=$!
      RUNNING_PIDS+=("$pid")
      PID_TO_GPU[$pid]="$gpu"
      PID_TO_TAG[$pid]="$scene_tag"
      PID_TO_NAME[$pid]="$scene_name"
      PID_TO_LOG[$pid]="$log_file"
      GPU_RUNNING[$gpu]=$((GPU_RUNNING[$gpu] + 1))
      GPU_LAUNCHED[$gpu]=$((GPU_LAUNCHED[$gpu] + 1))
      echo "[${scene_tag}] launched on gpu=${gpu} (name=${scene_name}, pid=${pid})"
    }

    collect_finished_jobs_once() {
      local had_completion=0
      local -a next_running=()
      local pid rc gpu scene_tag scene_name log_file

      for pid in "${RUNNING_PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
          next_running+=("$pid")
          continue
        fi

        set +e
        wait "$pid"
        rc=$?
        set -e

        had_completion=1
        gpu="${PID_TO_GPU[$pid]}"
        scene_tag="${PID_TO_TAG[$pid]}"
        scene_name="${PID_TO_NAME[$pid]}"
        log_file="${PID_TO_LOG[$pid]}"
        unset 'PID_TO_GPU[$pid]'
        unset 'PID_TO_TAG[$pid]'
        unset 'PID_TO_NAME[$pid]'
        unset 'PID_TO_LOG[$pid]'
        GPU_RUNNING[$gpu]=$((GPU_RUNNING[$gpu] - 1))

        if [[ "$rc" -eq 0 ]]; then
          echo "[${scene_tag}] OK (name=${scene_name}, gpu=${gpu})"
          OK_SCENES+=("$scene_tag")
        else
          echo "[${scene_tag}] FAIL rc=${rc} (name=${scene_name}, gpu=${gpu}, log: ${log_file})"
          FAILED_SCENES+=("$scene_tag")
          if [[ "$BATCH_STOP_ON_FAIL" == "1" ]]; then
            STOP_LAUNCH=1
          fi
        fi
      done

      RUNNING_PIDS=("${next_running[@]}")
      if [[ "$had_completion" == "1" ]]; then
        return 0
      fi
      return 1
    }

    while (( NEXT_SCENE_INDEX < ${#PENDING_TAGS[@]} || ${#RUNNING_PIDS[@]} > 0 )); do
      if [[ "$STOP_LAUNCH" == "0" ]]; then
        while (( NEXT_SCENE_INDEX < ${#PENDING_TAGS[@]} )); do
          if ! gpu="$(pick_next_gpu)"; then
            break
          fi
          echo
          echo "==== [${PENDING_TAGS[$NEXT_SCENE_INDEX]}] start ===="
          echo "[${PENDING_TAGS[$NEXT_SCENE_INDEX]}] video: ${PENDING_VIDEOS[$NEXT_SCENE_INDEX]}"
          echo "[${PENDING_TAGS[$NEXT_SCENE_INDEX]}] name: ${PENDING_NAMES[$NEXT_SCENE_INDEX]}"
          launch_scene_async "$NEXT_SCENE_INDEX" "$gpu"
          NEXT_SCENE_INDEX=$((NEXT_SCENE_INDEX + 1))
        done
      fi

      if (( ${#RUNNING_PIDS[@]} == 0 )); then
        break
      fi

      until collect_finished_jobs_once; do
        sleep 1
      done
    done

    if [[ "$STOP_LAUNCH" == "1" && "$NEXT_SCENE_INDEX" -lt "${#PENDING_TAGS[@]}" ]]; then
      for ((j=NEXT_SCENE_INDEX; j<${#PENDING_TAGS[@]}; j++)); do
        SKIPPED_SCENES+=("${PENDING_TAGS[$j]}")
      done
      echo "[Batch] stop-on-fail enabled; skipped scenes: ${SKIPPED_SCENES[*]}"
    fi
  fi
fi

echo
echo "==== Batch summary ===="
echo "log dir: ${LOG_DIR}"
echo "ok (${#OK_SCENES[@]}): ${OK_SCENES[*]:-<none>}"
echo "failed (${#FAILED_SCENES[@]}): ${FAILED_SCENES[*]:-<none>}"
echo "missing (${#MISSING_SCENES[@]}): ${MISSING_SCENES[*]:-<none>}"
echo "skipped (${#SKIPPED_SCENES[@]}): ${SKIPPED_SCENES[*]:-<none>}"

printf "%s\n" "${OK_SCENES[@]}" >"${LOG_DIR}/ok.txt"
printf "%s\n" "${FAILED_SCENES[@]}" >"${LOG_DIR}/failed.txt"
printf "%s\n" "${MISSING_SCENES[@]}" >"${LOG_DIR}/missing.txt"
printf "%s\n" "${SKIPPED_SCENES[@]}" >"${LOG_DIR}/skipped.txt"

if [[ "${#FAILED_SCENES[@]}" -gt 0 ]]; then
  exit 1
fi
