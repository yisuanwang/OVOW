#!/bin/bash

# Script to convert video input to 4D animation
# Usage: ./scripts/4D_from_video.sh <input_video_path> [--split_only] [--backend hunyuan|trellis2]
# ./scripts/4D_from_video.sh ./examples/tiger.mp4
# ./scripts/4D_from_video.sh ./examples/tiger.mp4 --split_only
# ./scripts/4D_from_video.sh ./examples/tiger.mp4 --backend trellis2
set -e

# Check arguments
if [ $# -lt 1 ]; then
    echo "Usage: $0 <input_video_path> [--split_only] [--backend hunyuan|trellis2]"
    echo "Example: $0 ./examples/tiger.mp4"
    echo "        $0 ./examples/tiger.mp4 --split_only"
    echo "        $0 ./examples/tiger.mp4 --backend trellis2"
    exit 1
fi

INPUT_VIDEO="$1"
shift

# Defaults
SPLIT_ONLY="false"
BACKEND="hunyuan"

while [ $# -gt 0 ]; do
    case "$1" in
        --split_only)
            SPLIT_ONLY="true"
            shift
            ;;
        --backend)
            if [ -z "$2" ]; then
                echo "Error: --backend requires a value (hunyuan|trellis2)"
                exit 1
            fi
            BACKEND="$2"
            shift 2
            ;;
        --trellis2)
            BACKEND="trellis2"
            shift
            ;;
        *)
            echo "Error: Unknown option '$1'"
            exit 1
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}/.."
OUTPUT_BASE_DIR="$(dirname "$INPUT_VIDEO")"

# Keep Hunyuan weights under /data to avoid repeated downloads into @HOME@/.cache.
CKPT_ROOT="${MOTION324_CKPT_ROOT:-@CKPTS@}"
export HY3DGEN_MODELS="${HY3DGEN_MODELS:-${CKPT_ROOT}/hy3dgen}"
mkdir -p "$HY3DGEN_MODELS"

# Validate input video
if [ ! -f "$INPUT_VIDEO" ]; then
    echo "Error: Input video not found: $INPUT_VIDEO"
    exit 1
fi

# Set up paths
VIDEO_NAME=$(basename "$INPUT_VIDEO" | sed 's/\.[^.]*$//')
PROCESSED_DIR="$OUTPUT_BASE_DIR/${VIDEO_NAME}_processed"
MASKED_RGB_DIR="$PROCESSED_DIR/masked_rgb"
ANIMATION_OUTPUT_DIR="$PROCESSED_DIR/animation"

echo "=========================================="
echo "Processing video: $INPUT_VIDEO"
echo "Base directory: $OUTPUT_BASE_DIR"
echo "Processed directory: $PROCESSED_DIR"
echo "Split only: $SPLIT_ONLY"
echo "Backend: $BACKEND"
echo "HY3DGEN_MODELS: $HY3DGEN_MODELS"
echo "=========================================="

# Step 1: Remove background and extract frames or only split frames
echo ""
if [ "$SPLIT_ONLY" = "true" ]; then
    echo "Step 1: Extracting frames only (split_only mode)..."
    python "$PROJECT_ROOT/utils/rmbg_for_black_bg.py" --input "$INPUT_VIDEO" --split_only
    echo "Split only mode done. Exiting pipeline after video frame extraction."
else
    echo "Step 1: Removing background and extracting frames..."
    python "$PROJECT_ROOT/utils/rmbg_for_black_bg.py" --input "$INPUT_VIDEO"
fi

HUNYUAN_INPUT_DIR="$OUTPUT_BASE_DIR/${VIDEO_NAME}_processed/Hunyuan_Gen_Input"
# Step 2: Generate Hunyuan mesh
echo ""
echo "Step 2: Generating mesh ($BACKEND)..."
FBX_HUNYUAN_O="$(find "$HUNYUAN_INPUT_DIR" -name "*_hunyuan_original_wo_remap_converted.fbx" | head -1)"
if [ -f "$FBX_HUNYUAN_O" ]; then
    echo "Hunyuan mesh already exists at $FBX_HUNYUAN_O, skipping generation."
else
    if [ "$BACKEND" = "trellis2" ]; then
        export HF_ENDPOINT=https://huggingface.co
    else
        export HF_ENDPOINT=https://hf-mirror.com
    fi
    python "$PROJECT_ROOT/scripts/hunyuan_Gen.py" \
        --root "$OUTPUT_BASE_DIR" \
        --output "$OUTPUT_BASE_DIR" \
        --N 1 \
        --n 0 \
        --skip 256 \
        --seed 42 \
        --backend "$BACKEND"
fi

if [ "$BACKEND" != "trellis2" ]; then
    python "$PROJECT_ROOT/utils/convert_fbx.py" "$HUNYUAN_INPUT_DIR"
fi
# Step 3: Find the generated FBX file
FBX_FILE=$(find "$HUNYUAN_INPUT_DIR" -name "*_hunyuan_original_wo_remap_converted.fbx" | head -1)
if [ -z "$FBX_FILE" ]; then
    echo "Error: FBX file not found in $HUNYUAN_INPUT_DIR"
    exit 1
fi

# Step 4: Generate animation
echo ""
echo "Step 3: Generating animation..."
python "$PROJECT_ROOT/scripts/inference_with_video_only.py" \
    --config="$PROJECT_ROOT/configs/dyscene.yaml" \
    training.resume_ckpt="$PROJECT_ROOT/experiments/checkpoints/ckpt_0000000000060000.pt" \
    model.class_name=model.Pcd_motion.Motion_Latent_Model \
    data_dir="$FBX_FILE" \
    image_path="$MASKED_RGB_DIR" \
    training.num_shape_samples=16384 \
    training.num_pcd_samples=4096 \
    training.frames=256 \
    start_frame=0 \
    training.use_fbx=True \
    output_dir="$ANIMATION_OUTPUT_DIR"

echo ""
echo "=========================================="
echo "Processing complete!"
echo "Animation output: $ANIMATION_OUTPUT_DIR"
echo "=========================================="
