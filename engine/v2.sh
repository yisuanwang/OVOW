# @OPG_PY@ \
#   @ENGINE_DIR@/tools/export_scene_glb_anim.py \
#   --run-dir @OVOW_OUTPUTS@/video_pipeline_20260209_143538/V2 \
#   --config @OVOW_OUTPUTS@/recon_ready/V2/pipeline_config.json \
#   --output @OVOW_OUTPUTS@/video_pipeline_20260209_143538/V2/scene_anim_blender_aligned_plane_v3.glb \
#   --use-locked-static \
#   --coord blender_zup \
#   --plane-z static_minz
  
# # 1. 提取 Scale 并增加校验
# SCALE_JSON="@OVOW_OUTPUTS@/motion324_outputs/V2/rhinoceros_01/scale.json"

# if [ ! -f "$SCALE_JSON" ]; then
#     echo "Error: scale.json not found!"
#     exit 1
# fi

# SCALE=$(python - <<'PY'
# import json, sys
# try:
#     with open("$SCALE_JSON") as f:
#         print(json.load(f)["scale"])
# except Exception as e:
#     print("1.0") # 默认值
# PY
# )

# # 2. 设置环境变量并运行 Blender
# # 建议先加入 Blender 自身的 lib，再加入 conda 的 lib
# export LD_LIBRARY_PATH="@BLENDER_BIN@/lib:$LD_LIBRARY_PATH"

# @BLENDER_BIN@ -b \
#   -P @ENGINE_DIR@/tools/blender_fbx_to_glb.py -- \
#     --input "@OVOW_OUTPUTS@/motion324_inputs/V2/rhinoceros_01/masked_processed/animation/output_animation.fbx" \
#     --output "@OVOW_OUTPUTS@/motion324_outputs/V2/rhinoceros_01/animation_scaled.glb" \
#     --scale "$SCALE"

# # 3. 检查生成结果
# if [ $? -eq 0 ]; then
#     echo "Successfully generated GLB."
# else
#     echo "Blender conversion failed!"
# fi
  
# @OPG_PY@ \
#     @ENGINE_DIR@/tools/apply_pose_anim_glb.py \
#     --input-glb @OVOW_OUTPUTS@/motion324_outputs/V2/rhinoceros_01/animation_scaled.glb \
#     --poses-world @OVOW_OUTPUTS@/motion324_outputs/V2/rhinoceros_01/poses_fp_world.json \
#     --summary @OVOW_OUTPUTS@/metadata/V2_mask_summary.json \
#     --coord blender \
#     --output @OVOW_OUTPUTS@/motion324_outputs/V2/rhinoceros_01/animation_fp_blender.glb
@OPG_PY@ tools/merge_glb_anim.py \
    --base @OVOW_OUTPUTS@/video_pipeline_20260209_143538/V2/scene_anim_blender_aligned_plane_v3.glb \
    --add @OVOW_OUTPUTS@/motion324_outputs/V2/rhinoceros_01/animation_fp_blender.glb \
    --output @OVOW_OUTPUTS@/video_pipeline_20260209_143538/V2/combine.glb \
    --blender @BLENDER_BIN@