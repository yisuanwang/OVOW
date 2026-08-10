#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PIPELINE_SCRIPT="${SCRIPT_DIR}/run_steps_scene_image_pipeline.sh"
SCENE_ROOT=""
OUT_ROOT=""
RUN_DIR_ROOT=""
STEPS_RAW=""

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

usage() {
  cat <<'USAGE'
Usage:
  bash run_steps_scene_image_pipeline_batch.sh [batch-options] [step ...] [-- pipeline-options...]

Required:
  --scene-dir DIR            Root directory that contains images or per-image scene dirs

Batch options:
  --steps "LIST"             Steps to run, e.g. "1 2 6 7 14 17 18" or "17,18"
  --out DIR                  Pass --out DIR/<image_name> to each per-image pipeline run
  --run-dir-root DIR         Pass --run-dir DIR/<image_name> to each pipeline run
  --batch-stop-on-fail 0|1   Stop launching new images after first failed image (default: 0)
  --dry-run                  Print planned commands without executing
  -h, --help                 Show this help

GPU options (choose one mode):
  --gpu ID|none              Legacy single-gpu mode for all images
  --gpus LIST                Multi-gpu mode, e.g. "0,1,2,3,4,5,6"
  --max-per-gpu N            Max concurrent images per GPU in multi-gpu mode (default: 1)

Pipeline options:
  Put extra options after '--'. They are forwarded to run_steps_scene_image_pipeline.sh.
  Example:
    bash run_steps_scene_image_pipeline_batch.sh \
      --scene-dir @OVOW_ROOT@/data_demo_img \
      --gpus "0,1,2,3,4,5,6" \
      --steps "17 18" \
      -- --lock-static-mode off

Notes:
  - If --scene-dir directly contains image files, this batch script creates one child
    scene dir per image, matching the single-image pipeline's built-in behavior.
  - In multi-gpu mode, the default --max-per-gpu 1 means "one image per GPU".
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

discover_image_scenes() {
  local raw_dir="$1"
  python3 - "$raw_dir" <<'PY'
from pathlib import Path
import json
import re
import shutil
import sys

root = Path(sys.argv[1]).expanduser().resolve()
exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".webp", ".WEBP"}

if not root.is_dir():
    raise SystemExit(f"ERROR: scene dir not found: {root}")

def has_scene_markers(path: Path) -> bool:
    return (
        (path / "scene.json").exists()
        or (path / "masks").exists()
        or (path / "mask_summary.json").exists()
    )

def child_images(path: Path):
    return sorted(p for p in path.iterdir() if p.is_file() and p.suffix in exts)

def sanitize(name: str) -> str:
    s = name.strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "image"

image_files = child_images(root)

if has_scene_markers(root):
    print("passthrough")
    print(str(root))
    raise SystemExit(0)

if len(image_files) == 1:
    print("passthrough")
    print(str(root))
    raise SystemExit(0)

if not image_files:
    child_scene_dirs = []
    for child in sorted(p for p in root.iterdir() if p.is_dir()):
        if has_scene_markers(child) or len(child_images(child)) == 1:
            child_scene_dirs.append(str(child.resolve()))
    if child_scene_dirs:
        print("children")
        for scene_dir in child_scene_dirs:
            print(scene_dir)
        raise SystemExit(0)
    raise SystemExit(f"ERROR: no image scenes found under: {root}")

used = set()
scene_dirs = []
for image_path in image_files:
    base = sanitize(image_path.stem)
    if base in used:
        base = sanitize(f"{image_path.stem}_{image_path.suffix.lstrip('.').lower()}")
    idx = 2
    candidate = base
    while candidate in used:
        candidate = f"{base}_{idx}"
        idx += 1
    used.add(candidate)

    scene_dir = root / candidate
    scene_dir.mkdir(parents=True, exist_ok=True)
    target_image = scene_dir / image_path.name
    if not target_image.exists():
        try:
            target_image.hardlink_to(image_path)
        except Exception:
            shutil.copy2(str(image_path), str(target_image))
    scene_dirs.append(scene_dir)

print("materialized")
for scene_dir in scene_dirs:
    print(str(scene_dir.resolve()))
PY
}

scene_name_for_dir() {
  local scene_dir="$1"
  python3 - "$scene_dir" <<'PY'
from pathlib import Path
import json
import sys

scene_dir = Path(sys.argv[1]).expanduser().resolve()
scene_json = scene_dir / "scene.json"
image_path = None

if scene_json.exists():
    try:
        payload = json.loads(scene_json.read_text(encoding="utf-8"))
    except Exception:
        payload = {}
    image_name = str(payload.get("image") or "").strip()
    if image_name:
        cand = (scene_dir / image_name).resolve()
        if cand.is_file():
            image_path = cand

if image_path is None:
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".webp", ".WEBP"}
    images = sorted(p for p in scene_dir.iterdir() if p.is_file() and p.suffix in exts)
    if images:
        image_path = images[0].resolve()

print(image_path.stem if image_path is not None else scene_dir.name)
PY
}

slugify_token() {
  printf '%s' "$1" | tr '[:space:]' '_' | tr -cs '[:alnum:]_.-' '_'
}

build_scene_cmd() {
  local scene_dir="$1"
  local scene_name="$2"
  CMD=(
    bash "$PIPELINE_SCRIPT"
    --scene-dir "$scene_dir"
    --name "$scene_name"
  )
  if [[ -n "$OUT_ROOT" ]]; then
    CMD+=(--out "${OUT_ROOT}/${scene_name}")
  fi
  if [[ -n "$RUN_DIR_ROOT" ]]; then
    CMD+=(--run-dir "${RUN_DIR_ROOT}/${scene_name}")
  fi
  if [[ "${#PIPELINE_EXTRA_ARGS[@]}" -gt 0 ]]; then
    CMD+=("${PIPELINE_EXTRA_ARGS[@]}")
  fi
  CMD+=("${STEPS[@]}")
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scene-dir)
      SCENE_ROOT="$2"
      shift 2
      ;;
    --steps)
      STEPS_RAW="$2"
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
    --*)
      echo "ERROR: unknown option '$1'" >&2
      usage
      exit 1
      ;;
    *)
      STEPS+=("$1")
      shift
      ;;
  esac
done

if [[ ! -f "$PIPELINE_SCRIPT" ]]; then
  echo "ERROR: pipeline script not found: $PIPELINE_SCRIPT" >&2
  exit 1
fi

if [[ -z "$SCENE_ROOT" ]]; then
  echo "ERROR: --scene-dir is required." >&2
  usage
  exit 1
fi

if [[ "${#STEPS[@]}" -eq 0 ]]; then
  parse_steps "$STEPS_RAW"
fi

if ! is_bool01 "$BATCH_STOP_ON_FAIL"; then
  echo "ERROR: --batch-stop-on-fail must be 0 or 1." >&2
  exit 1
fi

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

if [[ "$GPU_MODE" == "set" && ( ! "$GPU_VALUE" =~ ^[0-9]+$ ) ]]; then
  echo "ERROR: --gpu must be a non-negative integer or 'none'." >&2
  exit 1
fi

if [[ "$MULTI_GPU_MODE" == "1" && "$GPU_MODE" != "inherit" ]]; then
  echo "[Warn] Both --gpus and --gpu were set. Ignoring --gpu and using --gpus scheduler."
fi

mapfile -t DISCOVERY_LINES < <(discover_image_scenes "$SCENE_ROOT")
if [[ "${#DISCOVERY_LINES[@]}" -lt 2 ]]; then
  echo "ERROR: failed to discover any image scenes under: $SCENE_ROOT" >&2
  exit 1
fi

DISCOVERY_MODE="${DISCOVERY_LINES[0]}"
SCENE_DIRS=("${DISCOVERY_LINES[@]:1}")

SCENE_NAMES=()
SCENE_TAGS=()
declare -A NAME_COUNTS=()
for idx in "${!SCENE_DIRS[@]}"; do
  scene_dir="${SCENE_DIRS[$idx]}"
  base_name="$(scene_name_for_dir "$scene_dir")"
  count=$(( ${NAME_COUNTS[$base_name]:-0} + 1 ))
  NAME_COUNTS[$base_name]=$count
  if (( count > 1 )); then
    scene_name="${base_name}_${count}"
  else
    scene_name="$base_name"
  fi
  SCENE_NAMES+=("$scene_name")
  SCENE_TAGS+=("img$(printf '%03d' $((idx + 1)))")
done

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="@OVOW_OUTPUTS@/batch_logs_image_${TIMESTAMP}"
mkdir -p "$LOG_DIR"

declare -a OK_SCENES=()
declare -a FAILED_SCENES=()
declare -a SKIPPED_SCENES=()
declare -a RUNNING_PIDS=()
declare -A GPU_RUNNING=()
declare -A GPU_LAUNCHED=()
declare -A PID_TO_GPU=()
declare -A PID_TO_TAG=()
declare -A PID_TO_NAME=()
declare -A PID_TO_LOG=()
PROGRESS_INTERVAL=15
LAST_PROGRESS_TS=0
STOP_LAUNCH=0

echo "[Batch] scene root: ${SCENE_ROOT}"
echo "[Batch] discovered images: ${#SCENE_DIRS[@]}"
echo "[Batch] discovery mode: ${DISCOVERY_MODE}"
echo "[Batch] steps: ${STEPS[*]}"
echo "[Batch] log dir: ${LOG_DIR}"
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

scene_output_root() {
  local scene_dir="$1"
  local scene_name="$2"
  if [[ -n "$OUT_ROOT" ]]; then
    printf '%s\n' "${OUT_ROOT}/${scene_name}"
  else
    printf '%s\n' "$scene_dir"
  fi
}

scene_state_json_path() {
  local scene_dir="$1"
  local scene_name="$2"
  local out_dir
  out_dir="$(scene_output_root "$scene_dir" "$scene_name")"
  printf '%s\n' "${out_dir}/metadata/${scene_name}_image_step_state.json"
}

progress_line_for_scene() {
  local scene_tag="$1"
  local scene_name="$2"
  local scene_dir="$3"
  local gpu="$4"
  local pid="$5"
  local log_file="$6"
  local state_json
  state_json="$(scene_state_json_path "$scene_dir" "$scene_name")"
  python3 - "$state_json" "$log_file" "$scene_tag" "$scene_name" "$gpu" "$pid" <<'PY'
from pathlib import Path
import json
import re
import sys

state_path = Path(sys.argv[1])
log_path = Path(sys.argv[2])
scene_tag, scene_name, gpu, pid = sys.argv[3:7]

status = "starting"
step = ""
step_status = ""
run_dir = ""

if state_path.exists():
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    status = str(data.get("pipeline_status") or status)
    cur = str(data.get("current_step") or "").strip()
    cur_name = str(data.get("current_step_name") or "").strip()
    step_status = str(data.get("current_step_status") or "").strip()
    if cur or cur_name:
        step = " ".join(x for x in (cur, cur_name) if x).strip()
    else:
        last = str(data.get("last_completed_step") or "").strip()
        last_name = str(data.get("last_completed_step_name") or "").strip()
        if last or last_name:
            step = "done " + " ".join(x for x in (last, last_name) if x).strip()
    run_dir = str(data.get("run_dir") or "").strip()

if not step and log_path.exists():
    try:
        lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        lines = []
    for line in reversed(lines[-200:]):
        m = re.match(r"^\[Step\s+([0-9]+)\]\s*(.*)$", line.strip())
        if m:
            extra = m.group(2).strip()
            step = m.group(1) + (f" {extra}" if extra else "")
            break

parts = [
    f"[{scene_tag}]",
    f"pid={pid}",
    f"gpu={gpu or '-'}",
    f"name={scene_name}",
    f"status={status}",
]
if step:
    parts.append(f"step={step}")
if step_status:
    parts.append(f"step_status={step_status}")
if run_dir:
    parts.append(f"run_dir={run_dir}")
print(" ".join(parts))
PY
}

build_progress_bar() {
  local filled="$1"
  local total="$2"
  local width="${3:-28}"
  local n_fill=0
  local n_empty
  local i
  if (( total > 0 )); then
    n_fill=$(( filled * width / total ))
  fi
  if (( n_fill < 0 )); then n_fill=0; fi
  if (( n_fill > width )); then n_fill=$width; fi
  n_empty=$((width - n_fill))
  printf '['
  for ((i=0; i<n_fill; i++)); do
    printf '#'
  done
  for ((i=0; i<n_empty; i++)); do
    printf '-'
  done
  printf ']'
}

write_progress_snapshot() {
  local snapshot_file="${LOG_DIR}/progress_snapshot.txt"
  {
    echo "==== Running progress @ $(date '+%F %T') ===="
    if [[ "${#RUNNING_PIDS[@]}" -eq 0 ]]; then
      echo "[Batch] no running image jobs"
    else
      local pid scene_tag scene_name gpu log_file scene_dir idx
      for pid in "${RUNNING_PIDS[@]}"; do
        scene_tag="${PID_TO_TAG[$pid]:-}"
        scene_name="${PID_TO_NAME[$pid]:-}"
        gpu="${PID_TO_GPU[$pid]:-}"
        log_file="${PID_TO_LOG[$pid]:-}"
        scene_dir=""
        for idx in "${!SCENE_TAGS[@]}"; do
          if [[ "${SCENE_TAGS[$idx]}" == "$scene_tag" ]]; then
            scene_dir="${SCENE_DIRS[$idx]}"
            break
          fi
        done
        progress_line_for_scene "$scene_tag" "$scene_name" "$scene_dir" "$gpu" "$pid" "$log_file"
      done
    fi
  } >"$snapshot_file"
}

print_progress_line() {
  local total="${#SCENE_DIRS[@]}"
  local ok_count="${#OK_SCENES[@]}"
  local failed_count="${#FAILED_SCENES[@]}"
  local skipped_count="${#SKIPPED_SCENES[@]}"
  local running_count="${#RUNNING_PIDS[@]}"
  local accounted queued percent
  accounted=$((ok_count + failed_count + skipped_count + running_count))
  queued=$((total - accounted))
  if (( queued < 0 )); then
    queued=0
  fi
  if (( total > 0 )); then
    percent=$((accounted * 100 / total))
  else
    percent=100
  fi
  echo "[Batch] $(build_progress_bar "$accounted" "$total") ${percent}% accounted=${accounted}/${total} ok=${ok_count} fail=${failed_count} running=${running_count} queued=${queued} skipped=${skipped_count}"
}

show_progress_update() {
  write_progress_snapshot
  print_progress_line
  LAST_PROGRESS_TS="$(date +%s)"
}

maybe_write_progress_snapshot() {
  local now
  now="$(date +%s)"
  if (( LAST_PROGRESS_TS == 0 || now - LAST_PROGRESS_TS >= PROGRESS_INTERVAL )); then
    show_progress_update
    LAST_PROGRESS_TS="$now"
  fi
}

kill_pid_group() {
  local signal="$1"
  local pid="$2"
  local pgid
  pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d '[:space:]')"
  if [[ -n "$pgid" ]]; then
    kill "-${signal}" "-${pgid}" 2>/dev/null || true
  fi
  kill "-${signal}" "$pid" 2>/dev/null || true
}

cleanup_running_jobs() {
  local signal="$1"
  local pid
  for pid in "${RUNNING_PIDS[@]}"; do
    kill_pid_group "$signal" "$pid"
  done
}

on_batch_signal() {
  local sig="$1"
  STOP_LAUNCH=1
  echo
  echo "[Batch] Caught ${sig}; stopping running image jobs..."
  show_progress_update
  cleanup_running_jobs TERM
  sleep 2
  cleanup_running_jobs KILL
  exit 130
}

trap 'on_batch_signal INT' INT
trap 'on_batch_signal TERM' TERM

run_scene_sync() {
  local scene_tag="$1"
  local scene_name="$2"
  local scene_dir="$3"
  local log_file="$4"
  local gpu="$5"

  build_scene_cmd "$scene_dir" "$scene_name"
  {
    if [[ -n "$gpu" ]]; then
      printf '[%s] name=%s gpu=%s scene_dir=%s command:' "$scene_tag" "$scene_name" "$gpu" "$scene_dir"
    else
      printf '[%s] name=%s scene_dir=%s command:' "$scene_tag" "$scene_name" "$scene_dir"
    fi
    printf ' %q' "${CMD[@]}"
    printf '\n'
  } | tee "$log_file"

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[${scene_tag}] dry-run only" | tee -a "$log_file"
    OK_SCENES+=("$scene_tag:$scene_name")
    show_progress_update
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
    OK_SCENES+=("$scene_tag:$scene_name")
    show_progress_update
    return 0
  fi

  if [[ -n "$gpu" ]]; then
    echo "[${scene_tag}] FAIL rc=${rc} (name=${scene_name}, gpu=${gpu}, log: ${log_file})"
  else
    echo "[${scene_tag}] FAIL rc=${rc} (name=${scene_name}, log: ${log_file})"
  fi
  FAILED_SCENES+=("$scene_tag:$scene_name")
  show_progress_update
  return 1
}

if [[ "$MULTI_GPU_MODE" == "0" ]]; then
  for i in "${!SCENE_DIRS[@]}"; do
    scene_tag="${SCENE_TAGS[$i]}"
    scene_name="${SCENE_NAMES[$i]}"
    scene_dir="${SCENE_DIRS[$i]}"
    log_file="${LOG_DIR}/${scene_tag}_$(slugify_token "$scene_name").log"

    echo
    echo "==== [${scene_tag}] start ===="
    echo "[${scene_tag}] scene dir: ${scene_dir}"
    echo "[${scene_tag}] name: ${scene_name}"

    if ! run_scene_sync "$scene_tag" "$scene_name" "$scene_dir" "$log_file" ""; then
      if [[ "$BATCH_STOP_ON_FAIL" == "1" ]]; then
        for ((j=i+1; j<${#SCENE_DIRS[@]}; j++)); do
          SKIPPED_SCENES+=("${SCENE_TAGS[$j]}:${SCENE_NAMES[$j]}")
        done
        echo "[Batch] stop on first failure."
        break
      fi
    fi
  done
else
  for g in "${GPU_IDS[@]}"; do
    GPU_RUNNING[$g]=0
    GPU_LAUNCHED[$g]=0
  done

  GPU_RR_INDEX=0
  NEXT_SCENE_INDEX=0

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
    local scene_tag="${SCENE_TAGS[$scene_index]}"
    local scene_name="${SCENE_NAMES[$scene_index]}"
    local scene_dir="${SCENE_DIRS[$scene_index]}"
    local log_file="${LOG_DIR}/${scene_tag}_$(slugify_token "$scene_name").log"

    build_scene_cmd "$scene_dir" "$scene_name"
    {
      printf '[%s] name=%s gpu=%s scene_dir=%s command:' "$scene_tag" "$scene_name" "$gpu" "$scene_dir"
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
    show_progress_update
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
        OK_SCENES+=("$scene_tag:$scene_name")
      else
        echo "[${scene_tag}] FAIL rc=${rc} (name=${scene_name}, gpu=${gpu}, log: ${log_file})"
        FAILED_SCENES+=("$scene_tag:$scene_name")
        if [[ "$BATCH_STOP_ON_FAIL" == "1" ]]; then
          STOP_LAUNCH=1
        fi
      fi
    done

    RUNNING_PIDS=("${next_running[@]}")
    if [[ "$had_completion" == "1" ]]; then
      show_progress_update
    fi
    if [[ "$had_completion" == "1" ]]; then
      return 0
    fi
    return 1
  }

  if [[ "$DRY_RUN" == "1" ]]; then
    declare -A GPU_PLANNED=()
    for g in "${GPU_IDS[@]}"; do
      GPU_PLANNED[$g]=0
    done
    rr_idx=0
    for i in "${!SCENE_DIRS[@]}"; do
      best_gpu=""
      best_idx=-1
      best_count=0
      for ((k=0; k<${#GPU_IDS[@]}; k++)); do
        idx=$(( (rr_idx + k) % ${#GPU_IDS[@]} ))
        g="${GPU_IDS[$idx]}"
        c="${GPU_PLANNED[$g]}"
        if [[ -z "$best_gpu" ]] || (( c < best_count )); then
          best_gpu="$g"
          best_idx="$idx"
          best_count="$c"
        fi
      done
      rr_idx=$(( (best_idx + 1) % ${#GPU_IDS[@]} ))
      GPU_PLANNED[$best_gpu]=$((GPU_PLANNED[$best_gpu] + 1))
      log_file="${LOG_DIR}/${SCENE_TAGS[$i]}_$(slugify_token "${SCENE_NAMES[$i]}").log"
      echo
      echo "==== [${SCENE_TAGS[$i]}] plan ===="
      echo "[${SCENE_TAGS[$i]}] scene dir: ${SCENE_DIRS[$i]}"
      echo "[${SCENE_TAGS[$i]}] name: ${SCENE_NAMES[$i]}"
      run_scene_sync "${SCENE_TAGS[$i]}" "${SCENE_NAMES[$i]}" "${SCENE_DIRS[$i]}" "$log_file" "$best_gpu"
    done
  else
    while (( NEXT_SCENE_INDEX < ${#SCENE_DIRS[@]} || ${#RUNNING_PIDS[@]} > 0 )); do
      if [[ "$STOP_LAUNCH" == "0" ]]; then
        while (( NEXT_SCENE_INDEX < ${#SCENE_DIRS[@]} )); do
          if ! gpu="$(pick_next_gpu)"; then
            break
          fi
          echo
          echo "==== [${SCENE_TAGS[$NEXT_SCENE_INDEX]}] start ===="
          echo "[${SCENE_TAGS[$NEXT_SCENE_INDEX]}] scene dir: ${SCENE_DIRS[$NEXT_SCENE_INDEX]}"
          echo "[${SCENE_TAGS[$NEXT_SCENE_INDEX]}] name: ${SCENE_NAMES[$NEXT_SCENE_INDEX]}"
          launch_scene_async "$NEXT_SCENE_INDEX" "$gpu"
          NEXT_SCENE_INDEX=$((NEXT_SCENE_INDEX + 1))
        done
      fi

      if (( ${#RUNNING_PIDS[@]} == 0 )); then
        break
      fi

      until collect_finished_jobs_once; do
        maybe_write_progress_snapshot
        sleep 1
      done
    done

    if [[ "$STOP_LAUNCH" == "1" && "$NEXT_SCENE_INDEX" -lt "${#SCENE_DIRS[@]}" ]]; then
      for ((j=NEXT_SCENE_INDEX; j<${#SCENE_DIRS[@]}; j++)); do
        SKIPPED_SCENES+=("${SCENE_TAGS[$j]}:${SCENE_NAMES[$j]}")
      done
      echo "[Batch] stop-on-fail enabled; skipped images: ${SKIPPED_SCENES[*]}"
      show_progress_update
    fi
  fi
fi

echo
echo "==== Batch summary ===="
echo "log dir: ${LOG_DIR}"
echo "ok (${#OK_SCENES[@]}): ${OK_SCENES[*]:-<none>}"
echo "failed (${#FAILED_SCENES[@]}): ${FAILED_SCENES[*]:-<none>}"
echo "skipped (${#SKIPPED_SCENES[@]}): ${SKIPPED_SCENES[*]:-<none>}"

printf "%s\n" "${OK_SCENES[@]}" >"${LOG_DIR}/ok.txt"
printf "%s\n" "${FAILED_SCENES[@]}" >"${LOG_DIR}/failed.txt"
printf "%s\n" "${SKIPPED_SCENES[@]}" >"${LOG_DIR}/skipped.txt"

if [[ "${#FAILED_SCENES[@]}" -gt 0 ]]; then
  exit 1
fi
