#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

NAME=""
OBJECT=""
OUT="@OVOW_OUTPUTS@"
RUN_DIR=""
MOTION_ROOT=""
MANIFEST=""
POSE_JSON="poses_fp_world.json"
ALIGNMENT=""
COORD="blender_noflip"
FPS="10"
FRAME_OFFSET=""
EXPORT_GLB="1"
EXPORT_BLEND="0"
OUTPUT_ROOT=""
SUMMARY_OUT=""
BLENDER_BIN="@BLENDER_BIN@"
BLENDER_LIB="@BLENDER_LIB@"
OPG_PY="@OPG_PY@"

usage() {
  cat <<USAGE
Usage:
  bash pipe_deform_fbx.sh --name V0 [options]

Purpose:
  Keep Motion324 FBX animation as the main chain, and only animate a parent node
  with world poses. This avoids OBJ-sequence material/normal loss and does not
  change existing run_steps_scene_pipeline.sh behavior.

Options:
  --name NAME              Scene name, e.g. V0 (required)
  --object NAME            Process a single deform object (default: all in manifest)
  --out DIR                Output root (default: ${OUT})
  --run-dir DIR            OnePose run dir (default: state latest for NAME)
  --motion-root DIR        Motion324 output root (default: <out>/motion324_outputs)
  --manifest PATH          Motion324 manifest (default: <motion-root>/<name>/manifest.json)
  --pose-json NAME|PATH    Pose json (default: ${POSE_JSON})
  --alignment PATH         alignment_plane.json (default: <run-dir>/alignment_plane.json if exists)
  --coord MODE             raw|opengl|blender|blender_noflip|blender_zup|gltf (default: ${COORD})
  --fps NUM                Timeline FPS for exported assets (default: ${FPS})
  --frame-offset INT       Force pose frame offset; default auto align to imported action start
  --output-root DIR        Output root for exports (default: per-object under motion324_outputs)
  --summary-out PATH       Output summary json
  --export-glb 0|1         Also export GLB beside FBX (default: ${EXPORT_GLB})
  --export-blend 0|1       Also save a .blend beside FBX (default: ${EXPORT_BLEND})
  --blender-bin PATH       Blender binary (default: ${BLENDER_BIN})
  --blender-lib PATH       Blender lib for LD_LIBRARY_PATH (default: ${BLENDER_LIB})
  --opg-py PATH            Python used for manifest parsing (default: ${OPG_PY})
  --help                   Show this help

Example:
  bash pipe_deform_fbx.sh --name V0 --object rhinoceros_01 --pose-json poses_fp_world.json
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name)
      NAME="$2"
      shift 2
      ;;
    --object)
      OBJECT="$2"
      shift 2
      ;;
    --out)
      OUT="$2"
      shift 2
      ;;
    --run-dir)
      RUN_DIR="$2"
      shift 2
      ;;
    --motion-root)
      MOTION_ROOT="$2"
      shift 2
      ;;
    --manifest)
      MANIFEST="$2"
      shift 2
      ;;
    --pose-json)
      POSE_JSON="$2"
      shift 2
      ;;
    --alignment)
      ALIGNMENT="$2"
      shift 2
      ;;
    --coord)
      COORD="$2"
      shift 2
      ;;
    --fps)
      FPS="$2"
      shift 2
      ;;
    --frame-offset)
      FRAME_OFFSET="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --summary-out)
      SUMMARY_OUT="$2"
      shift 2
      ;;
    --export-glb)
      EXPORT_GLB="$2"
      shift 2
      ;;
    --export-blend)
      EXPORT_BLEND="$2"
      shift 2
      ;;
    --blender-bin)
      BLENDER_BIN="$2"
      shift 2
      ;;
    --blender-lib)
      BLENDER_LIB="$2"
      shift 2
      ;;
    --opg-py)
      OPG_PY="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "${NAME}" ]]; then
  echo "ERROR: --name is required." >&2
  usage
  exit 1
fi

if [[ ! -x "${OPG_PY}" ]]; then
  echo "ERROR: python not executable: ${OPG_PY}" >&2
  exit 1
fi
if [[ ! -x "${BLENDER_BIN}" ]]; then
  echo "ERROR: Blender not executable: ${BLENDER_BIN}" >&2
  exit 1
fi

if [[ -z "${MOTION_ROOT}" ]]; then
  MOTION_ROOT="${OUT}/motion324_outputs"
fi
if [[ -z "${MANIFEST}" ]]; then
  MANIFEST="${MOTION_ROOT}/${NAME}/manifest.json"
fi
if [[ ! -f "${MANIFEST}" ]]; then
  echo "ERROR: manifest missing: ${MANIFEST}" >&2
  exit 1
fi

if [[ -z "${RUN_DIR}" ]]; then
  state_json="${OUT}/metadata/${NAME}_step_state.json"
  if [[ -f "${state_json}" ]]; then
    RUN_DIR="$("${OPG_PY}" - "${state_json}" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
try:
    d = json.loads(p.read_text())
except Exception:
    print("")
    raise SystemExit
v = d.get("run_dir", "")
print(v if isinstance(v, str) else "")
PY
)"
  fi
fi
if [[ -z "${RUN_DIR}" ]]; then
  latest="$(ls -dt "${OUT}"/video_pipeline_*/"${NAME}" 2>/dev/null | head -n 1 || true)"
  if [[ -n "${latest}" ]]; then
    RUN_DIR="${latest}"
  fi
fi

if [[ "${ALIGNMENT,,}" == "none" ]]; then
  ALIGNMENT=""
fi
if [[ -z "${ALIGNMENT}" && -n "${RUN_DIR}" && -f "${RUN_DIR}/alignment_plane.json" ]]; then
  ALIGNMENT="${RUN_DIR}/alignment_plane.json"
fi
if [[ -n "${ALIGNMENT}" && ! -f "${ALIGNMENT}" ]]; then
  echo "ERROR: alignment file not found: ${ALIGNMENT}" >&2
  exit 1
fi

if [[ -z "${SUMMARY_OUT}" ]]; then
  SUMMARY_OUT="${MOTION_ROOT}/${NAME}/deform_fbx_world_manifest.json"
fi

if [[ -n "${OBJECT}" ]]; then
  object_names="${OBJECT}"
else
  object_names="$("${OPG_PY}" - "${MANIFEST}" <<'PY'
import json, sys
from pathlib import Path
m = Path(sys.argv[1])
d = json.loads(m.read_text())
for obj in d.get("objects", []):
    name = str(obj.get("name", "")).strip()
    if name:
        print(name)
PY
)"
fi

if [[ -z "${object_names}" ]]; then
  echo "[pipe_deform_fbx] No deform objects found in manifest."
  exit 0
fi

tmp_tsv="$(mktemp "/tmp/deform_fbx_${NAME}_XXXXXX.tsv")"
cleanup() {
  rm -f "${tmp_tsv}"
}
trap cleanup EXIT

while IFS= read -r obj_name; do
  [[ -z "${obj_name}" ]] && continue
  obj_root="${MOTION_ROOT}/${NAME}/${obj_name}"
  if [[ ! -d "${obj_root}" ]]; then
    echo "[Warn] skip ${obj_name}: missing object output dir: ${obj_root}"
    continue
  fi

  anim_fbx="$("${OPG_PY}" - "${MANIFEST}" "${obj_name}" <<'PY'
import json, sys
from pathlib import Path

manifest = Path(sys.argv[1]).resolve()
obj_name = sys.argv[2]
d = json.loads(manifest.read_text())

def _resolve(p):
    q = Path(p)
    if not q.is_absolute():
        q = (manifest.parent / q).resolve()
    return q

candidates = []
for obj in d.get("objects", []):
    if str(obj.get("name", "")) != obj_name:
        continue
    anim = obj.get("animation")
    if isinstance(anim, str) and anim.strip():
        candidates.append(_resolve(anim.strip()))
    proc = obj.get("processed_dir")
    if isinstance(proc, str) and proc.strip():
        proc_p = _resolve(proc.strip())
        candidates.append(proc_p / "animation" / "output_animation.fbx")
        candidates.append(proc_p / "animation" / "output_animation.glb")
    break

for p in candidates:
    if p.suffix.lower() == ".fbx" and p.exists():
        print(str(p.resolve()))
        raise SystemExit(0)
print("")
PY
)"
  if [[ -z "${anim_fbx}" ]]; then
    echo "[Warn] skip ${obj_name}: cannot find animation FBX from ${MANIFEST}"
    continue
  fi

  pose_path="$("${OPG_PY}" - "${obj_root}" "${POSE_JSON}" <<'PY'
import sys
from pathlib import Path

obj_root = Path(sys.argv[1]).resolve()
spec = sys.argv[2]

candidates = []
spec_path = Path(spec)
if spec_path.is_absolute():
    candidates.append(spec_path)
else:
    candidates.append(obj_root / spec_path)
    if spec_path.parent == Path("."):
        candidates.append(obj_root / "pose_result" / spec_path)

candidates.extend([
    obj_root / "poses_fp_world.json",
    obj_root / "poses_physics_world.json",
    obj_root / "pose_result" / "poses_world.json",
])

seen = set()
for p in candidates:
    rp = p.resolve()
    key = str(rp)
    if key in seen:
        continue
    seen.add(key)
    if rp.exists():
        print(key)
        raise SystemExit(0)
print("")
PY
)"
  if [[ -z "${pose_path}" ]]; then
    echo "[Warn] skip ${obj_name}: cannot find pose json (requested: ${POSE_JSON})"
    continue
  fi

  pose_tag="$(basename "${pose_path}")"
  pose_tag="${pose_tag%.json}"

  if [[ -n "${OUTPUT_ROOT}" ]]; then
    obj_out_dir="${OUTPUT_ROOT}/${obj_name}"
  else
    obj_out_dir="${obj_root}/fbx_world_pose_${pose_tag}"
  fi
  mkdir -p "${obj_out_dir}"

  out_fbx="${obj_out_dir}/${obj_name}_world_parent.fbx"
  out_glb=""
  out_blend=""
  if [[ "${EXPORT_GLB}" == "1" ]]; then
    out_glb="${obj_out_dir}/${obj_name}_world_parent.glb"
  fi
  if [[ "${EXPORT_BLEND}" == "1" ]]; then
    out_blend="${obj_out_dir}/${obj_name}_world_parent.blend"
  fi

  cmd=(
    "${BLENDER_BIN}" -b
    -P "${REPO}/tools/blender_apply_world_pose_to_fbx_parent.py"
    --
    --input-fbx "${anim_fbx}"
    --poses-world "${pose_path}"
    --output-fbx "${out_fbx}"
    --object-name "${obj_name}"
    --coord "${COORD}"
    --fps "${FPS}"
  )
  if [[ -n "${ALIGNMENT}" ]]; then
    cmd+=(--alignment "${ALIGNMENT}")
  fi
  if [[ -n "${FRAME_OFFSET}" ]]; then
    cmd+=(--frame-offset "${FRAME_OFFSET}")
  fi
  if [[ -n "${out_glb}" ]]; then
    cmd+=(--output-glb "${out_glb}")
  fi
  if [[ -n "${out_blend}" ]]; then
    cmd+=(--output-blend "${out_blend}")
  fi

  echo "[pipe_deform_fbx] object=${obj_name}"
  echo "  anim_fbx=${anim_fbx}"
  echo "  pose_json=${pose_path}"
  echo "  output_fbx=${out_fbx}"
  if [[ -n "${out_glb}" ]]; then
    echo "  output_glb=${out_glb}"
  fi

  LD_LIBRARY_PATH="${BLENDER_LIB}:${LD_LIBRARY_PATH:-}" "${cmd[@]}"
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${obj_name}" "${anim_fbx}" "${pose_path}" "${out_fbx}" "${out_glb}" "${out_blend}" >> "${tmp_tsv}"
done <<< "${object_names}"

"${OPG_PY}" - "${tmp_tsv}" "${SUMMARY_OUT}" "${NAME}" "${RUN_DIR}" "${ALIGNMENT}" "${COORD}" "${FPS}" "${POSE_JSON}" <<'PY'
import json
import sys
from pathlib import Path

tsv_path = Path(sys.argv[1])
summary_out = Path(sys.argv[2])
scene_name = sys.argv[3]
run_dir = sys.argv[4]
alignment = sys.argv[5]
coord = sys.argv[6]
fps = float(sys.argv[7])
pose_json = sys.argv[8]

items = []
if tsv_path.exists():
    for line in tsv_path.read_text().splitlines():
        toks = line.split("\t")
        if len(toks) < 6:
            continue
        items.append(
            {
                "name": toks[0],
                "input_fbx": toks[1],
                "poses_world": toks[2],
                "output_fbx": toks[3],
                "output_glb": toks[4] or None,
                "output_blend": toks[5] or None,
            }
        )

payload = {
    "scene_name": scene_name,
    "run_dir": run_dir or None,
    "alignment": alignment or None,
    "coord": coord,
    "fps": fps,
    "pose_json": pose_json,
    "objects": items,
}
summary_out.parent.mkdir(parents=True, exist_ok=True)
summary_out.write_text(json.dumps(payload, indent=2))
print(f"[OK] Summary: {summary_out}")
print(f"[OK] Exported objects: {len(items)}")
PY

