  @QWEN_PY@ \
    @MASKING_DIR@/qwen_sam3_video_masks.py \
    --mode labels \
    --qwen-motion \
    --video-path @DATA_VIDEO@/scene1/V1.mp4 \
    --output-root @OVOW_OUTPUTS@

  @SAM3_PY@ \
    @MASKING_DIR@/qwen_sam3_video_masks.py \
    --mode masks \
    --dynamic-source hybrid \
    --labels-json @OVOW_OUTPUTS@/metadata/V1_labels.json \
    --output-root @OVOW_OUTPUTS@