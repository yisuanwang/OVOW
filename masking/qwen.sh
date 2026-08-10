#!/usr/bin/env bash
set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GSAM_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
RECON_ROOT=$(cd "$GSAM_ROOT/.." && pwd)
DATA_ROOT="${DATA_ROOT:-$RECON_ROOT/data_pose/scenes}"
MODEL_DIR="${QWEN_MODEL_DIR:-@CKPTS@/public_ckpts/model/Qwen3-VL-32B-Instruct}"

# python "$SCRIPT_DIR/qwen_build_scene_json.py" \
#     --scene-range 24 \
#     --root-dir "$DATA_ROOT" \
#     --model "$MODEL_DIR"
python "$SCRIPT_DIR/qwen_labels.py" \
    --scene-range 24 \
    --root-dir "$DATA_ROOT" \
    --max-objects 20 \
    --model "$MODEL_DIR"

PYTHONPATH="$GSAM_ROOT:$GSAM_ROOT/grounding_dino:$GSAM_ROOT/sam2" \
python "$SCRIPT_DIR/grsam_from_label_json.py" \
    --scene-range 24 \
    --root-dir "$DATA_ROOT" \
    --sam2-ckpt "$GSAM_ROOT/checkpoints/sam2_hiera_large.pt" \
    --sam2-config "$GSAM_ROOT/sam2/configs/sam2/sam2_hiera_l.yaml" \
    --gdino-config "$GSAM_ROOT/grounding_dino/groundingdino/config/GroundingDINO_SwinB_cfg.py" \
    --gdino-ckpt "$GSAM_ROOT/gdino_checkpoints/groundingdino_swinb_cogcoor.pth" \
    --box-threshold 0.2 --text-threshold 0.2 \
    --no-merge-label-masks
