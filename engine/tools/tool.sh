# #!/usr/bin/env bash
# # Simple helper to run image_to_looped_video.py for specific scene indices.
# #     比如 tools/tool.sh 4 或 tools/tool.sh 6 21。
# #     比如 tools/tool.sh 4 或 tools/tool.sh 6 21。
# set -euo pipefail

# SCENE_ROOT="@OVOW_ROOT@/data_pose/scenes"
# VIDEO_OUT="@ENGINE_DIR@/assets/example_videos"
# FPS=${FPS:-1}
# SECONDS_LEN=${SECONDS_LEN:-7}
# MIN_SIDE=${MIN_SIDE:-1024}

# if [[ $# -lt 1 ]]; then
#   echo "Usage: tools/tool.sh <start_idx> [end_idx]" >&2
#   exit 1
# fi

# start_idx="$1"
# end_idx="${2:-$start_idx}"

# python_bin=${PYTHON_BIN:-python}

# resolve_image() {
#   local scene_dir="$1"
#   local scene_json="$scene_dir/scene.json"
#   local rel="image.png"
#   if [[ -f "$scene_json" ]]; then
#     rel=$("$python_bin" - <<'PY' "$scene_json" "$rel"
# import json, sys
# scene_json = sys.argv[1]
# default = sys.argv[2]
# try:
#     with open(scene_json, 'r', encoding='utf-8') as f:
#         data = json.load(f)
#     print(data.get('image', default))
# except Exception:
#     print(default)
# PY
# )
#   fi
#   local img_path="$scene_dir/$rel"
#   if [[ -f "$img_path" ]]; then
#     echo "$img_path"
#     return 0
#   fi
#   img_path=$(find "$scene_dir" -maxdepth 1 -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) | head -n 1 || true)
#   if [[ -z "$img_path" ]]; then
#     return 1
#   fi
#   echo "$img_path"
# }

# mkdir -p "$VIDEO_OUT"

# for idx in $(seq "$start_idx" "$end_idx"); do
#   scene_dir=$(printf "%s/scene_%02d" "$SCENE_ROOT" "$idx")
#   if [[ ! -d "$scene_dir" ]]; then
#     echo "⚠️  跳过 scene_$idx：目录不存在($scene_dir)" >&2
#     continue
#   fi

#   if ! image_path=$(resolve_image "$scene_dir"); then
#     echo "⚠️  跳过 scene_$idx：未找到图像" >&2
#     continue
#   fi

#   output_mp4=$(printf "%s/%02d.mp4" "$VIDEO_OUT" "$idx")

#   echo "python tools/image_to_looped_video.py $image_path $output_mp4 \\"
#   echo "        --fps $FPS --seconds $SECONDS_LEN --min-side $MIN_SIDE"

#   $python_bin tools/image_to_looped_video.py "$image_path" "$output_mp4" \
#         --fps "$FPS" --seconds "$SECONDS_LEN" --min-side "$MIN_SIDE"
# done

python_bin=${PYTHON_BIN:-python}

# echo "✅ 完成所有 scene ${start_idx}-${end_idx}"
$python_bin tools/export_combined_pointcloud.py \
        --session "@ENGINE_DIR@/temp_local/batch_run_20251209_090304/scene_10/objects/green house" \
        --frame-id 0 \
        --scene-step 4 \
        --output "@ENGINE_DIR@/temp_local/batch_run_20251209_090304/scene_10/objects/green house/combined.ply"

# python tools/image_to_looped_video.py @OVOW_ROOT@/data_pose/scenes/scene_04/room2.jpg @ENGINE_DIR@/assets/example_videos/04.mp4 \
#         --fps 1 --seconds 7 --min-side 1024

# python tools/image_zoompan_video.py \
#         @OVOW_ROOT@/inputs/easy.png \
#         @ENGINE_DIR@/assets/example_videos/single_viewamp.mp4 \
#         --fps 1 --duration 7 --size 848x480 \
#         --zoom-amp 0.1 --base-zoom 1.0 \
#         --frequency 1.8 --hold-frames 5
