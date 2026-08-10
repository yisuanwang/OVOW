#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_SCRIPT="${SCRIPT_DIR}/run_steps_scene_pipeline.sh"

BENCH_ROOT="@OVOW_ROOT@/data_bench/v5"
OUT_ROOT="@OVOW_OUTPUTS@/bench_v5_pipeline"
INSTANCES_RAW="all"            # all | "1-11,13"
STEPS_RAW="2 3 4 5 6 7 8 9 14"
SCENE_CONTINUE_ON_ERROR="0"    # Passed to per-scene pipeline
BATCH_STOP_ON_FAIL="0"
DRY_RUN="0"

# GPU mode:
# - inherit: keep current CUDA_VISIBLE_DEVICES
# - set:     force CUDA_VISIBLE_DEVICES=<id>
# - none:    unset CUDA_VISIBLE_DEVICES
GPU_MODE="inherit"
GPU_VALUE=""
GPU_LIST_RAW=""
MAX_PER_GPU="1"
MULTI_GPU_MODE="0"

PYTHON_BIN="python3"
BATCH_TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
CMD=()

PIPELINE_EXTRA_ARGS=()
STEPS=()
GPU_IDS=()
SELECT_ALL="1"
declare -A WANTED_IDS=()
SELECTED_INSTANCE_DIRS=()
SELECTED_INSTANCE_IDS=()
SELECTED_INSTANCE_NAMES=()
INSTANCE_DISCOVERY_MODE="direct"

usage() {
  cat <<'USAGE'
Usage:
  bash run_steps_scene_pipeline_v5.sh [options] [-- pipeline-extra-args...]

Options:
  --bench-root DIR          Benchmark root (default: @OVOW_ROOT@/data_bench/v5)
  --out-root DIR            Per-instance workspace root (default: @OVOW_OUTPUTS@/bench_v5_pipeline)
  --instances SPEC          all | comma/range list, e.g. "1-11,13"
  --steps "LIST"            Steps to run (default: "2 3 4 5 6 7 8 9 14")
  --scene-continue 0|1      Per-scene --continue-on-error (default: 0)
  --batch-stop-on-fail 0|1  Stop after first failed instance (default: 0)
  --gpu ID|none             Force one GPU id, or unset CUDA_VISIBLE_DEVICES
  --gpus LIST               Multi-GPU mode, e.g. "0,1,2,3" or "0 1 2 3"
  --max-per-gpu N           Max concurrent instances per GPU in multi-GPU mode (default: 1)
  --dry-run                 Print resolved commands only
  -h, --help                Show this help

Notes:
  - This wrapper skips step 1 (Qwen labels).
  - BENCH_ROOT may contain instance_* directly, or one batch layer above them.
  - Workspace paths mirror the instance path relative to BENCH_ROOT under --out-root.
  - For each instance, it writes <workspace>/metadata/video_labels.json from meta.json.
  - It then calls run_steps_scene_pipeline.sh with steps 2,3,4,5,6,7,8,9,14.

Examples:
  bash run_steps_scene_pipeline_v5.sh --instances all --gpu 0
  bash run_steps_scene_pipeline_v5.sh --instances all --gpus "0,1,2,3" --max-per-gpu 2
  bash run_steps_scene_pipeline_v5.sh --instances "1-11,13" --dry-run
  bash run_steps_scene_pipeline_v5.sh --instances "0,2,4" -- --lock-static-mode off
USAGE
}

is_int() {
  [[ "${1:-}" =~ ^-?[0-9]+$ ]]
}

is_bool01() {
  [[ "${1:-}" == "0" || "${1:-}" == "1" ]]
}

trim_spaces() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

format_cmd() {
  local out=""
  local arg q
  for arg in "$@"; do
    printf -v q '%q' "$arg"
    out+="${q} "
  done
  printf '%s' "${out% }"
}

parse_steps() {
  local raw="$1"
  raw="${raw//,/ }"
  read -r -a STEPS <<<"$raw"
  if [[ "${#STEPS[@]}" -eq 0 ]]; then
    echo "ERROR: no valid steps were provided." >&2
    exit 1
  fi
  local s
  for s in "${STEPS[@]}"; do
    if ! is_int "$s" || [[ "$s" -le 0 ]]; then
      echo "ERROR: invalid step '$s' in --steps." >&2
      exit 1
    fi
  done
}

parse_gpu_list() {
  local raw="$1"
  local cleaned g
  local -a ids=()
  declare -A seen=()

  cleaned="${raw//,/ }"
  read -r -a ids <<<"$cleaned"
  if [[ "${#ids[@]}" -eq 0 ]]; then
    echo "ERROR: --gpus is empty." >&2
    exit 1
  fi

  GPU_IDS=()
  for g in "${ids[@]}"; do
    if ! is_int "$g" || [[ "$g" -lt 0 ]]; then
      echo "ERROR: invalid gpu id in --gpus: '$g'." >&2
      exit 1
    fi
    if [[ -n "${seen[$g]:-}" ]]; then
      echo "ERROR: duplicate gpu id in --gpus: '$g'." >&2
      exit 1
    fi
    seen[$g]=1
    GPU_IDS+=("$g")
  done
}

parse_instance_id_token() {
  local token
  token="$(trim_spaces "$1")"
  if [[ "$token" =~ ^instance_([0-9]+)$ ]]; then
    echo $((10#${BASH_REMATCH[1]}))
    return 0
  fi
  if [[ "$token" =~ ^[0-9]+$ ]]; then
    echo $((10#$token))
    return 0
  fi
  return 1
}

instance_rel_path() {
  local dir="$1"
  if [[ "$dir" == "$BENCH_ROOT/"* ]]; then
    printf '%s' "${dir#"$BENCH_ROOT"/}"
    return 0
  fi
  basename "$dir"
}

parse_instance_selector() {
  local raw
  raw="$(trim_spaces "$1")"
  SELECT_ALL="1"
  WANTED_IDS=()
  if [[ -z "$raw" || "$raw" == "all" ]]; then
    return 0
  fi

  SELECT_ALL="0"
  local -a chunks=()
  local chunk left right start_id end_id i
  IFS=',' read -r -a chunks <<<"$raw"
  for chunk in "${chunks[@]}"; do
    chunk="$(trim_spaces "$chunk")"
    [[ -z "$chunk" ]] && continue
    if [[ "$chunk" == *-* ]]; then
      IFS='-' read -r left right <<<"$chunk"
      left="$(trim_spaces "${left:-}")"
      right="$(trim_spaces "${right:-}")"
      if [[ -z "$left" || -z "$right" ]]; then
        echo "ERROR: invalid range '$chunk' in --instances." >&2
        exit 1
      fi
      if ! start_id="$(parse_instance_id_token "$left")"; then
        echo "ERROR: invalid instance id '$left' in --instances." >&2
        exit 1
      fi
      if ! end_id="$(parse_instance_id_token "$right")"; then
        echo "ERROR: invalid instance id '$right' in --instances." >&2
        exit 1
      fi
      if [[ "$start_id" -gt "$end_id" ]]; then
        echo "ERROR: invalid range '$chunk' (start > end)." >&2
        exit 1
      fi
      for ((i = start_id; i <= end_id; i++)); do
        WANTED_IDS["$i"]=1
      done
      continue
    fi

    if ! i="$(parse_instance_id_token "$chunk")"; then
      echo "ERROR: invalid instance token '$chunk' in --instances." >&2
      exit 1
    fi
    WANTED_IDS["$i"]=1
  done

  if [[ "${#WANTED_IDS[@]}" -eq 0 ]]; then
    echo "ERROR: --instances resolved to empty set." >&2
    exit 1
  fi
}

collect_instances() {
  local -a dirs=()
  local base id rel_name
  declare -A found_ids=()

  mapfile -t dirs < <(
    find -L "$BENCH_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'instance_*' | sort
  )
  if [[ "${#dirs[@]}" -eq 0 ]]; then
    mapfile -t dirs < <(
      find -L "$BENCH_ROOT" -mindepth 2 -maxdepth 2 -type d -name 'instance_*' | sort
    )
    INSTANCE_DISCOVERY_MODE="nested"
  else
    INSTANCE_DISCOVERY_MODE="direct"
  fi
  if [[ "${#dirs[@]}" -eq 0 ]]; then
    echo "ERROR: no instance_* directories found under: $BENCH_ROOT" >&2
    exit 1
  fi

  SELECTED_INSTANCE_DIRS=()
  SELECTED_INSTANCE_IDS=()
  SELECTED_INSTANCE_NAMES=()
  for dir in "${dirs[@]}"; do
    base="$(basename "$dir")"
    if [[ ! "$base" =~ ^instance_([0-9]+)$ ]]; then
      continue
    fi
    id=$((10#${BASH_REMATCH[1]}))
    rel_name="$(instance_rel_path "$dir")"
    if [[ "$SELECT_ALL" == "1" || -n "${WANTED_IDS[$id]:-}" ]]; then
      SELECTED_INSTANCE_DIRS+=("$dir")
      SELECTED_INSTANCE_IDS+=("$id")
      SELECTED_INSTANCE_NAMES+=("$rel_name")
      found_ids["$id"]=1
    fi
  done

  if [[ "$SELECT_ALL" == "0" ]]; then
    local -a missing=()
    local req
    for req in "${!WANTED_IDS[@]}"; do
      if [[ -z "${found_ids[$req]:-}" ]]; then
        missing+=("$req")
      fi
    done
    if [[ "${#missing[@]}" -gt 0 ]]; then
      mapfile -t missing < <(printf '%s\n' "${missing[@]}" | sort -n)
      echo "[WARN] Requested instances not found under $BENCH_ROOT: $(IFS=,; echo "${missing[*]}")"
    fi
  fi

  if [[ "${#SELECTED_INSTANCE_DIRS[@]}" -eq 0 ]]; then
    echo "ERROR: no instances selected to run." >&2
    exit 1
  fi
}

write_labels_from_meta() {
  local meta_path="$1"
  local video_path="$2"
  local labels_json="$3"

  "$PYTHON_BIN" - "$meta_path" "$video_path" "$labels_json" <<'PY'
import json
import sys
from pathlib import Path

meta_path = Path(sys.argv[1])
video_path = Path(sys.argv[2])
labels_path = Path(sys.argv[3])

def normalize(text: object) -> str:
    t = str(text).strip().lower().replace("-", " ").replace("_", " ")
    t = "".join(c if (c.isalnum() or c.isspace()) else " " for c in t)
    return " ".join(t.split())

def to_category(motion_type: object) -> str:
    v = normalize(motion_type)
    if v in {"static", "rigid", "deform"}:
        return v
    if v in {"non rigid", "nonrigid", "soft", "deformation", "deforming"}:
        return "deform"
    if v in {"moving", "dynamic", "translate", "rotation", "rotating", "complex"}:
        return "rigid"
    return "rigid"

payload = json.loads(meta_path.read_text(encoding="utf-8"))
objects = payload.get("objects", [])
if not isinstance(objects, list):
    raise SystemExit(f"ERROR: invalid objects in meta.json: {meta_path}")

priority = {"static": 0, "rigid": 1, "deform": 2}
ordered_labels = []
label_categories = {}
skipped = 0

for obj in objects:
    if not isinstance(obj, dict):
        skipped += 1
        continue
    raw_labels = obj.get("labels", [])
    if isinstance(raw_labels, str):
        raw_labels = [raw_labels]
    if not isinstance(raw_labels, list):
        skipped += 1
        continue

    chosen = ""
    for item in raw_labels:
        n = normalize(item)
        if n:
            chosen = n
            break
    if not chosen:
        skipped += 1
        continue

    category = to_category(obj.get("motion_type", ""))
    prev = label_categories.get(chosen)
    if prev is None:
        ordered_labels.append(chosen)
        label_categories[chosen] = category
    elif priority[category] > priority[prev]:
        label_categories[chosen] = category

if not ordered_labels:
    raise SystemExit(f"ERROR: no usable labels found in {meta_path}")

output = {
    "video": str(video_path.resolve()),
    "video_name": video_path.stem,
    "labels": ordered_labels,
    "labels_per_keyframe": {},
    "keyframes": [],
    "label_categories": {k: label_categories[k] for k in ordered_labels},
    "label_category_source": "meta_json_motion_type",
}

labels_path.parent.mkdir(parents=True, exist_ok=True)
labels_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
print(
    f"[meta->labels] wrote {labels_path} "
    f"(labels={len(ordered_labels)}, skipped_objects={skipped})"
)
PY
}

run_with_logging() {
  local log_file="$1"
  shift
  local rc
  set +e
  "$@" 2>&1 | tee "$log_file"
  rc=${PIPESTATUS[0]}
  set -e
  return "$rc"
}

prepare_instance_context() {
  local instance_dir="$1"
  local instance_rel meta_path video_path workspace video_name labels_json log_file

  instance_rel="$(instance_rel_path "$instance_dir")"
  meta_path="${instance_dir}/meta.json"
  video_path="${instance_dir}/video.mp4"
  workspace="${OUT_ROOT}/${instance_rel}"

  if [[ ! -f "$meta_path" ]]; then
    echo "[ERROR] ${instance_rel}: missing meta.json at $meta_path" >&2
    return 2
  fi
  if [[ ! -f "$video_path" ]]; then
    echo "[ERROR] ${instance_rel}: missing video.mp4 at $video_path" >&2
    return 2
  fi

  video_name="$(basename "$video_path")"
  video_name="${video_name%.*}" # Expected: video
  labels_json="${workspace}/metadata/${video_name}_labels.json"
  log_file="${workspace}/logs/v5_wrapper_${BATCH_TIMESTAMP}.log"

  CTX_INSTANCE_NAME="$instance_rel"
  CTX_META_PATH="$meta_path"
  CTX_VIDEO_PATH="$video_path"
  CTX_WORKSPACE="$workspace"
  CTX_LABELS_JSON="$labels_json"
  CTX_LOG_FILE="$log_file"
}

build_pipeline_cmd() {
  local video_path="$1"
  local workspace="$2"
  CMD=(
    bash "$PIPELINE_SCRIPT"
    --video "$video_path"
    --workspace-root "$workspace"
    --continue-on-error "$SCENE_CONTINUE_ON_ERROR"
    --qwen-label-category-mode single
    --qwen-label-category-strict 1
  )
  if [[ "${#PIPELINE_EXTRA_ARGS[@]}" -gt 0 ]]; then
    CMD+=("${PIPELINE_EXTRA_ARGS[@]}")
  fi
  CMD+=("${STEPS[@]}")
}

print_instance_command() {
  local mode="$1"
  local gpu="${2:-}"
  if [[ -n "$gpu" ]]; then
    echo "[$mode] $(format_cmd env CUDA_VISIBLE_DEVICES="$gpu" "${CMD[@]}")"
    return
  fi
  if [[ "$GPU_MODE" == "set" ]]; then
    echo "[$mode] $(format_cmd env CUDA_VISIBLE_DEVICES="$GPU_VALUE" "${CMD[@]}")"
    return
  fi
  if [[ "$GPU_MODE" == "none" ]]; then
    echo "[$mode] $(format_cmd env -u CUDA_VISIBLE_DEVICES "${CMD[@]}")"
    return
  fi
  echo "[$mode] $(format_cmd "${CMD[@]}")"
}

run_instance() {
  local instance_dir="$1"
  local instance_id="$2"

  if ! prepare_instance_context "$instance_dir"; then
    return $?
  fi
  build_pipeline_cmd "$CTX_VIDEO_PATH" "$CTX_WORKSPACE"

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] ${CTX_INSTANCE_NAME} (id=${instance_id})"
    echo "[DRY-RUN] labels target: ${CTX_LABELS_JSON}"
    print_instance_command "DRY-RUN"
    return 0
  fi

  mkdir -p "${CTX_WORKSPACE}/metadata" "${CTX_WORKSPACE}/logs"
  write_labels_from_meta "$CTX_META_PATH" "$CTX_VIDEO_PATH" "$CTX_LABELS_JSON"

  echo "[Run] ${CTX_INSTANCE_NAME} (id=${instance_id})"
  echo "[Run] workspace: ${CTX_WORKSPACE}"
  echo "[Run] log: ${CTX_LOG_FILE}"

  if [[ "$GPU_MODE" == "set" ]]; then
    print_instance_command "Run"
    run_with_logging "$CTX_LOG_FILE" env CUDA_VISIBLE_DEVICES="$GPU_VALUE" "${CMD[@]}"
    return $?
  fi
  if [[ "$GPU_MODE" == "none" ]]; then
    print_instance_command "Run"
    run_with_logging "$CTX_LOG_FILE" env -u CUDA_VISIBLE_DEVICES "${CMD[@]}"
    return $?
  fi

  print_instance_command "Run"
  run_with_logging "$CTX_LOG_FILE" "${CMD[@]}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bench-root)
      BENCH_ROOT="$2"
      shift 2
      ;;
    --out-root)
      OUT_ROOT="$2"
      shift 2
      ;;
    --instances)
      INSTANCES_RAW="$2"
      shift 2
      ;;
    --steps)
      STEPS_RAW="$2"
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
        if ! is_int "$2" || [[ "$2" -lt 0 ]]; then
          echo "ERROR: --gpu must be a non-negative integer or 'none'." >&2
          exit 1
        fi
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
      DRY_RUN="1"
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
if [[ ! -d "$BENCH_ROOT" ]]; then
  echo "ERROR: bench root not found: $BENCH_ROOT" >&2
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
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: python executable not found: $PYTHON_BIN" >&2
  exit 1
fi

parse_steps "$STEPS_RAW"
if ! is_int "$MAX_PER_GPU" || [[ "$MAX_PER_GPU" -le 0 ]]; then
  echo "ERROR: --max-per-gpu must be an integer > 0." >&2
  exit 1
fi
if [[ -n "$GPU_LIST_RAW" ]]; then
  parse_gpu_list "$GPU_LIST_RAW"
  MULTI_GPU_MODE="1"
fi
if [[ "$MULTI_GPU_MODE" == "1" && "$GPU_MODE" != "inherit" ]]; then
  echo "[Warn] Both --gpus and --gpu were set. Ignoring --gpu and using --gpus scheduler."
fi

parse_instance_selector "$INSTANCES_RAW"
collect_instances

mkdir -p "$OUT_ROOT"
BATCH_LOG_DIR="${OUT_ROOT}/_batch_logs_v5_${BATCH_TIMESTAMP}"
mkdir -p "$BATCH_LOG_DIR"

echo "[Config] BENCH_ROOT=$BENCH_ROOT"
echo "[Config] OUT_ROOT=$OUT_ROOT"
echo "[Config] INSTANCES=$INSTANCES_RAW"
echo "[Config] STEPS=${STEPS[*]}"
echo "[Config] SCENE_CONTINUE_ON_ERROR=$SCENE_CONTINUE_ON_ERROR"
echo "[Config] BATCH_STOP_ON_FAIL=$BATCH_STOP_ON_FAIL"
echo "[Config] DRY_RUN=$DRY_RUN"
echo "[Config] LOG_DIR=$BATCH_LOG_DIR"
echo "[Config] INSTANCE_DISCOVERY_MODE=$INSTANCE_DISCOVERY_MODE"
if [[ "$MULTI_GPU_MODE" == "1" ]]; then
  echo "[Config] MODE=multi-gpu"
  echo "[Config] GPUS=${GPU_IDS[*]}"
  echo "[Config] MAX_PER_GPU=$MAX_PER_GPU"
else
  echo "[Config] MODE=single-gpu/sequential"
  echo "[Config] GPU_MODE=$GPU_MODE${GPU_VALUE:+ ($GPU_VALUE)}"
fi
if [[ "${#PIPELINE_EXTRA_ARGS[@]}" -gt 0 ]]; then
  echo "[Config] PIPELINE_EXTRA_ARGS=$(IFS=' '; echo "${PIPELINE_EXTRA_ARGS[*]}")"
fi
echo "[Config] Selected instances: ${#SELECTED_INSTANCE_DIRS[@]}"

ok_count=0
fail_count=0
ok_instances=()
fail_instances=()
skipped_instances=()

if [[ "$MULTI_GPU_MODE" == "0" ]]; then
  for i in "${!SELECTED_INSTANCE_DIRS[@]}"; do
    dir="${SELECTED_INSTANCE_DIRS[$i]}"
    id="${SELECTED_INSTANCE_IDS[$i]}"
    name="${SELECTED_INSTANCE_NAMES[$i]}"
    idx=$((i + 1))
    total="${#SELECTED_INSTANCE_DIRS[@]}"

    echo
    echo "========== [${idx}/${total}] ${name} (id=${id}) =========="

    if run_instance "$dir" "$id"; then
      ok_count=$((ok_count + 1))
      ok_instances+=("$name")
      continue
    fi

    rc=$?
    fail_count=$((fail_count + 1))
    fail_instances+=("${name}(rc=${rc})")
    echo "[FAIL] ${name} (rc=${rc})"
    if [[ "$BATCH_STOP_ON_FAIL" == "1" ]]; then
      echo "[STOP] batch-stop-on-fail=1, stop launching new instances."
      for ((j=i+1; j<${#SELECTED_INSTANCE_DIRS[@]}; j++)); do
        skipped_instances+=("${SELECTED_INSTANCE_NAMES[$j]}")
      done
      break
    fi
  done
else
  if [[ "$DRY_RUN" == "1" ]]; then
    declare -A GPU_DRY_LAUNCHED=()
    for g in "${GPU_IDS[@]}"; do
      GPU_DRY_LAUNCHED[$g]=0
    done
    GPU_RR_INDEX=0

    pick_dry_gpu() {
      local n="${#GPU_IDS[@]}"
      local best_gpu="" best_idx=-1 best_count=0
      local k idx g c
      for ((k=0; k<n; k++)); do
        idx=$(( (GPU_RR_INDEX + k) % n ))
        g="${GPU_IDS[$idx]}"
        c="${GPU_DRY_LAUNCHED[$g]}"
        if [[ -z "$best_gpu" ]] || (( c < best_count )); then
          best_gpu="$g"
          best_idx="$idx"
          best_count="$c"
        fi
      done
      GPU_RR_INDEX=$(( (best_idx + 1) % n ))
      printf '%s\n' "$best_gpu"
    }

    for i in "${!SELECTED_INSTANCE_DIRS[@]}"; do
      dir="${SELECTED_INSTANCE_DIRS[$i]}"
      id="${SELECTED_INSTANCE_IDS[$i]}"
      name="${SELECTED_INSTANCE_NAMES[$i]}"
      idx=$((i + 1))
      total="${#SELECTED_INSTANCE_DIRS[@]}"

      echo
      echo "========== [${idx}/${total}] ${name} (id=${id}) =========="

      if ! prepare_instance_context "$dir"; then
        rc=$?
        fail_count=$((fail_count + 1))
        fail_instances+=("${name}(rc=${rc})")
        if [[ "$BATCH_STOP_ON_FAIL" == "1" ]]; then
          for ((j=i+1; j<${#SELECTED_INSTANCE_DIRS[@]}; j++)); do
            skipped_instances+=("${SELECTED_INSTANCE_NAMES[$j]}")
          done
          break
        fi
        continue
      fi

      build_pipeline_cmd "$CTX_VIDEO_PATH" "$CTX_WORKSPACE"
      gpu="$(pick_dry_gpu)"
      GPU_DRY_LAUNCHED[$gpu]=$((GPU_DRY_LAUNCHED[$gpu] + 1))
      echo "[DRY-RUN] ${CTX_INSTANCE_NAME} (id=${id}, gpu=${gpu})"
      echo "[DRY-RUN] labels target: ${CTX_LABELS_JSON}"
      echo "[DRY-RUN] $(format_cmd env CUDA_VISIBLE_DEVICES="$gpu" "${CMD[@]}")"
      ok_count=$((ok_count + 1))
      ok_instances+=("$name")
    done
  else
    declare -A GPU_RUNNING=()
    declare -A GPU_LAUNCHED=()
    declare -A PID_TO_GPU=()
    declare -A PID_TO_NAME=()
    declare -A PID_TO_LOG=()
    declare -a RUNNING_PIDS=()

    for g in "${GPU_IDS[@]}"; do
      GPU_RUNNING[$g]=0
      GPU_LAUNCHED[$g]=0
    done

    GPU_RR_INDEX=0
    NEXT_INDEX=0
    STOP_LAUNCH=0

    pick_next_gpu() {
      local n="${#GPU_IDS[@]}"
      local best_gpu="" best_idx=-1 best_launch=0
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
    }

    launch_instance_async() {
      local idx="$1"
      local gpu="$2"
      local dir="${SELECTED_INSTANCE_DIRS[$idx]}"
      local id="${SELECTED_INSTANCE_IDS[$idx]}"
      local name="${SELECTED_INSTANCE_NAMES[$idx]}"

      if ! prepare_instance_context "$dir"; then
        return $?
      fi
      mkdir -p "${CTX_WORKSPACE}/metadata" "${CTX_WORKSPACE}/logs"
      if ! write_labels_from_meta "$CTX_META_PATH" "$CTX_VIDEO_PATH" "$CTX_LABELS_JSON"; then
        return $?
      fi

      build_pipeline_cmd "$CTX_VIDEO_PATH" "$CTX_WORKSPACE"
      {
        echo "[Run] ${CTX_INSTANCE_NAME} (id=${id}, gpu=${gpu})"
        echo "[Run] workspace: ${CTX_WORKSPACE}"
        echo "[Run] log: ${CTX_LOG_FILE}"
        echo "[Run] $(format_cmd env CUDA_VISIBLE_DEVICES="$gpu" "${CMD[@]}")"
      } | tee "$CTX_LOG_FILE"

      CUDA_VISIBLE_DEVICES="$gpu" "${CMD[@]}" >>"$CTX_LOG_FILE" 2>&1 &
      pid=$!
      RUNNING_PIDS+=("$pid")
      PID_TO_GPU[$pid]="$gpu"
      PID_TO_NAME[$pid]="$name"
      PID_TO_LOG[$pid]="$CTX_LOG_FILE"
      GPU_RUNNING[$gpu]=$((GPU_RUNNING[$gpu] + 1))
      GPU_LAUNCHED[$gpu]=$((GPU_LAUNCHED[$gpu] + 1))
      echo "[Run] launched ${name} on gpu=${gpu} (pid=${pid})"
      return 0
    }

    collect_finished_jobs_once() {
      local had_completion=0
      local -a next_running=()
      local pid rc gpu name log_file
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
        name="${PID_TO_NAME[$pid]}"
        log_file="${PID_TO_LOG[$pid]}"
        unset 'PID_TO_GPU[$pid]'
        unset 'PID_TO_NAME[$pid]'
        unset 'PID_TO_LOG[$pid]'
        GPU_RUNNING[$gpu]=$((GPU_RUNNING[$gpu] - 1))

        if [[ "$rc" -eq 0 ]]; then
          echo "[OK] ${name} (gpu=${gpu})"
          ok_count=$((ok_count + 1))
          ok_instances+=("$name")
        else
          echo "[FAIL] ${name} rc=${rc} (gpu=${gpu}, log=${log_file})"
          fail_count=$((fail_count + 1))
          fail_instances+=("${name}(rc=${rc})")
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

    while (( NEXT_INDEX < ${#SELECTED_INSTANCE_DIRS[@]} || ${#RUNNING_PIDS[@]} > 0 )); do
      if [[ "$STOP_LAUNCH" == "0" ]]; then
        while (( NEXT_INDEX < ${#SELECTED_INSTANCE_DIRS[@]} )); do
          if ! gpu="$(pick_next_gpu)"; then
            break
          fi
          name="${SELECTED_INSTANCE_NAMES[$NEXT_INDEX]}"
          id="${SELECTED_INSTANCE_IDS[$NEXT_INDEX]}"
          idx=$((NEXT_INDEX + 1))
          total="${#SELECTED_INSTANCE_DIRS[@]}"
          echo
          echo "========== [${idx}/${total}] ${name} (id=${id}) =========="
          if ! launch_instance_async "$NEXT_INDEX" "$gpu"; then
            rc=$?
            fail_count=$((fail_count + 1))
            fail_instances+=("${name}(rc=${rc})")
            echo "[FAIL] ${name} (rc=${rc})"
            if [[ "$BATCH_STOP_ON_FAIL" == "1" ]]; then
              STOP_LAUNCH=1
              NEXT_INDEX=$((NEXT_INDEX + 1))
              break
            fi
          fi
          NEXT_INDEX=$((NEXT_INDEX + 1))
        done
      fi

      if (( ${#RUNNING_PIDS[@]} == 0 )); then
        break
      fi
      until collect_finished_jobs_once; do
        sleep 1
      done
    done

    if [[ "$STOP_LAUNCH" == "1" && "$NEXT_INDEX" -lt "${#SELECTED_INSTANCE_DIRS[@]}" ]]; then
      for ((j=NEXT_INDEX; j<${#SELECTED_INSTANCE_DIRS[@]}; j++)); do
        skipped_instances+=("${SELECTED_INSTANCE_NAMES[$j]}")
      done
      echo "[STOP] stop-on-fail enabled; skipped: ${skipped_instances[*]}"
    fi
  fi
fi

echo
echo "========== Batch Summary =========="
echo "[Summary] total_selected=${#SELECTED_INSTANCE_DIRS[@]}"
echo "[Summary] success=${ok_count}"
echo "[Summary] failed=${fail_count}"
if [[ "${#ok_instances[@]}" -gt 0 ]]; then
  echo "[Summary] success_instances=$(IFS=,; echo "${ok_instances[*]}")"
fi
if [[ "${#fail_instances[@]}" -gt 0 ]]; then
  echo "[Summary] failed_instances=$(IFS=,; echo "${fail_instances[*]}")"
fi
if [[ "${#skipped_instances[@]}" -gt 0 ]]; then
  echo "[Summary] skipped_instances=$(IFS=,; echo "${skipped_instances[*]}")"
fi
printf "%s\n" "${ok_instances[@]}" >"${BATCH_LOG_DIR}/ok.txt"
printf "%s\n" "${fail_instances[@]}" >"${BATCH_LOG_DIR}/failed.txt"
printf "%s\n" "${skipped_instances[@]}" >"${BATCH_LOG_DIR}/skipped.txt"

if [[ "$DRY_RUN" == "1" ]]; then
  exit 0
fi
if [[ "$fail_count" -gt 0 ]]; then
  exit 1
fi
