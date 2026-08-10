#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从单张图片自动生成 data_pose 场景资产结构：

  scene_xx/
    <image>                # 拷贝/链接输入图
    scene.json             # {"image": "...", "objects": [{"name","mask","is_occluded","seed"} ...]}
    masks/
      <name>.png           # 每个物体的二值 mask

实现方式：
1) Qwen3-VL 从图像中识别多个前景物体（name/prompt/is_occluded）；
2) GroundingDINO + SAM2 根据 prompt 分割每个物体并写出 masks/*.png；
3) 写入/覆盖 scene.json（保持与 OnePoseviaGen/batch_scene_pipeline.py 兼容）。

示例：
  python Grounded_SAM2/qwen/image_to_pose_scene.py \
    --image /path/to/room2.jpg \
    --scene-id 4 \
    --with-masks
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class _ObjectCandidate:
    name: str
    prompt: str
    is_occluded: bool


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _grounded_sam2_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _sanitize_name(name: str) -> str:
    s = (name or "").strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_\-]+", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "object"


def _make_unique(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    i = 2
    while f"{base}_{i}" in used:
        i += 1
    name = f"{base}_{i}"
    used.add(name)
    return name


def _try_hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(str(src), str(dst))
        return
    except Exception:
        pass
    shutil.copy2(str(src), str(dst))


def _prepare_scene_dir(scene_dir: Path, *, overwrite: bool) -> None:
    if scene_dir.exists():
        if not overwrite:
            raise FileExistsError(f"scene_dir already exists: {scene_dir} (use --overwrite to replace)")
        shutil.rmtree(scene_dir)
    scene_dir.mkdir(parents=True, exist_ok=True)


def _pick_next_scene_id(root_dir: Path) -> int:
    ids: List[int] = []
    for p in root_dir.glob("scene_*"):
        if not p.is_dir():
            continue
        m = re.match(r"scene_(\\d+)$", p.name)
        if not m:
            continue
        try:
            ids.append(int(m.group(1)))
        except Exception:
            continue
    return (max(ids) + 1) if ids else 1


def _load_image_for_models_fixed_height(image_path: Path, target_h: int) -> Tuple[Any, Any, int, int]:
    """
    返回 (image_tensor, image_bgr, h, w)
    - image_tensor: torch.Tensor (3, h, w), 0~1
    - image_bgr: np.ndarray (h, w, 3), uint8
    """
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms as TF

    img = Image.open(image_path)
    if img.mode == "RGBA":
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")

    width, height = img.size
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image size: {image_path} ({width}x{height})")

    if target_h <= 0:
        raise ValueError("--mask-height must be > 0")
    new_h = int(target_h)
    new_w = int(round(width * (new_h / float(height))))
    new_w = max(1, new_w)

    img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    image_tensor = TF.ToTensor()(img)
    if not isinstance(image_tensor, torch.Tensor):
        image_tensor = torch.as_tensor(image_tensor)

    image_np = (image_tensor.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    return image_tensor, image_bgr, int(new_h), int(new_w)


def _run_qwen_detect_objects(
    *,
    image_path: Path,
    model_path: str,
    max_new_tokens: int,
    max_objects: int,
    hf_offline: bool,
) -> List[Dict[str, Any]]:
    if hf_offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    # Reuse existing prompt + postprocess behavior
    import qwen_build_scene_json as qwen

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype="auto",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    processor = AutoProcessor.from_pretrained(model_path)

    objects = qwen.run_qwen_on_image(
        image_path=image_path,
        model=model,
        processor=processor,
        max_new_tokens=int(max_new_tokens),
        max_objects=int(max_objects),
    )
    return objects or []


def _run_grounded_sam2_segment(
    *,
    image_path: Path,
    candidates: Sequence[_ObjectCandidate],
    out_mask_dir: Path,
    sam2_ckpt: Path,
    sam2_config: Path,
    gdino_config: Path,
    gdino_ckpt: Path,
    box_threshold: float,
    text_threshold: float,
    mask_height: int,
    fail_policy: str,
    dump_preprocessed: bool,
) -> List[_ObjectCandidate]:
    import cv2
    import numpy as np
    import torch
    from torchvision.ops import box_convert

    # Ensure local modules import without requiring external PYTHONPATH.
    gs_root = _grounded_sam2_root()
    for p in [gs_root, gs_root / "grounding_dino", gs_root / "sam2"]:
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from grounding_dino.groundingdino.util.inference import load_model, predict

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gdino = load_model(
        model_config_path=str(gdino_config),
        model_checkpoint_path=str(gdino_ckpt),
        device=device,
    ).to(device)
    sam2_model = build_sam2(
        str(sam2_config),
        str(sam2_ckpt),
        device=device,
    ).to(device)
    sam2_predictor = SAM2ImagePredictor(sam2_model)

    image_tensor, image_bgr, h, w = _load_image_for_models_fixed_height(image_path, target_h=int(mask_height))
    if dump_preprocessed:
        out_mask_dir.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_mask_dir.parent / "debug_preprocessed.png"), image_bgr)

    sam2_predictor.set_image(image_bgr)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    kept: List[_ObjectCandidate] = []
    blank = np.zeros((h, w), dtype=np.uint8)

    for idx, obj in enumerate(candidates):
        prompt = (obj.prompt or obj.name).strip()
        if not prompt:
            if fail_policy == "error":
                raise ValueError(f"Empty prompt for object[{idx}]")
            continue

        caption = prompt.lower().strip()
        if not caption.endswith("."):
            caption += "."

        boxes, confidences, _labels = predict(
            model=gdino,
            image=image_tensor,
            caption=caption,
            box_threshold=float(box_threshold),
            text_threshold=float(text_threshold),
            device=device,
        )
        if boxes is None or len(boxes) == 0:
            print(f"[WARN] GroundingDINO 未检测到：{prompt}")
            if fail_policy == "error":
                raise RuntimeError(f"No boxes detected for prompt: {prompt}")
            if fail_policy == "blank":
                cv2.imwrite(str(out_mask_dir / f"{obj.name}.png"), blank)
                kept.append(obj)
            continue

        best_idx = int(torch.argmax(confidences).item())
        box = boxes[best_idx].to(device)
        box = box * torch.tensor([w, h, w, h], device=box.device)
        box_xyxy = box_convert(boxes=box.unsqueeze(0), in_fmt="cxcywh", out_fmt="xyxy").cpu().numpy()

        masks, _scores, _logits = sam2_predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box_xyxy,
            multimask_output=False,
        )
        mask = (masks[0].astype(np.uint8) * 255) if masks is not None and len(masks) > 0 else blank
        cv2.imwrite(str(out_mask_dir / f"{obj.name}.png"), mask)
        kept.append(obj)

    return kept


def build_args() -> argparse.ArgumentParser:
    repo_root = _repo_root()
    gs_root = _grounded_sam2_root()

    parser = argparse.ArgumentParser(description="从单张图片生成 data_pose 场景目录（scene.json + masks）")
    parser.add_argument("--image", type=Path, required=True, help="输入图片路径（jpg/png）")
    parser.add_argument("--scene-dir", type=Path, default=None, help="输出 scene 目录（如 data_pose/scenes/scene_04）")
    parser.add_argument("--scene-id", type=int, default=None, help="输出 scene 编号（输出到 --root-dir/scene_{id:02d}）")
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=repo_root / "data_pose" / "scenes",
        help="场景根目录（默认 data_pose/scenes）",
    )
    parser.add_argument("--overwrite", action="store_true", help="若 scene-dir 已存在则覆盖（危险）")
    parser.add_argument("--image-mode", choices=["copy", "hardlink"], default="copy", help="把输入图放入 scene-dir 的方式")
    parser.add_argument("--image-name", type=str, default="", help="输出到 scene-dir 中的图片文件名（默认使用输入文件名）")

    parser.add_argument(
        "--qwen-model",
        type=str,
        default=str(gs_root / "qwen" / "model" / "Qwen3-VL-8B-Instruct"),
        help="Qwen3-VL 模型路径（默认本地 8B）",
    )
    parser.add_argument("--max-objects", type=int, default=10, help="Qwen 最多检测多少个物体")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Qwen 生成最大 tokens")
    parser.add_argument("--hf-offline", action="store_true", help="设置 HF_HUB_OFFLINE=1（推荐离线环境）")

    parser.add_argument("--with-masks", action="store_true", help="调用 Grounded-SAM2 生成 masks（默认仅写 scene.json）")
    parser.add_argument("--mask-dir-name", type=str, default="masks", help="mask 输出目录名（相对 scene-dir）")
    parser.add_argument("--mask-height", type=int, default=336, help="分割时使用的图像高度/输出 mask 高度（默认 336）")
    parser.add_argument(
        "--fail-policy",
        choices=["drop", "blank", "error"],
        default="drop",
        help="分割失败策略：drop=从 scene.json 移除；blank=写空 mask；error=直接报错",
    )
    parser.add_argument("--dump-preprocessed", action="store_true", help="保存预处理后的分割输入图（debug_preprocessed.png）")

    parser.add_argument(
        "--sam2-ckpt",
        type=Path,
        default=gs_root / "checkpoints" / "sam2.1_hiera_large.pt",
        help="SAM2 checkpoint",
    )
    parser.add_argument(
        "--sam2-config",
        type=Path,
        default=gs_root / "sam2" / "configs" / "sam2.1" / "sam2.1_hiera_l.yaml",
        help="SAM2 config",
    )
    parser.add_argument(
        "--gdino-config",
        type=Path,
        default=gs_root / "grounding_dino" / "groundingdino" / "config" / "GroundingDINO_SwinB_cfg.py",
        help="GroundingDINO config",
    )
    parser.add_argument(
        "--gdino-ckpt",
        type=Path,
        default=gs_root / "gdino_checkpoints" / "groundingdino_swinb_cogcoor.pth",
        help="GroundingDINO checkpoint",
    )
    parser.add_argument("--box-threshold", type=float, default=0.2, help="GroundingDINO box threshold")
    parser.add_argument("--text-threshold", type=float, default=0.2, help="GroundingDINO text threshold")

    parser.add_argument("--seed", type=int, default=42, help="写入 scene.json 的 seed（默认 42）")
    parser.add_argument("--no-seed", action="store_true", help="不在 scene.json 中写入 seed 字段")
    parser.add_argument("--dry-run", action="store_true", help="不跑模型；仅创建目录/复制图片并打印计划")
    return parser


def main() -> None:
    parser = build_args()
    args = parser.parse_args()

    image_path = args.image.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"image not found: {image_path}")

    root_dir = Path(args.root_dir).expanduser().resolve()
    root_dir.mkdir(parents=True, exist_ok=True)

    scene_dir: Optional[Path] = args.scene_dir.expanduser().resolve() if args.scene_dir else None
    if scene_dir is None:
        if args.scene_id is not None:
            scene_dir = root_dir / f"scene_{int(args.scene_id):02d}"
        else:
            next_id = _pick_next_scene_id(root_dir)
            scene_dir = root_dir / f"scene_{int(next_id):02d}"

    _prepare_scene_dir(scene_dir, overwrite=bool(args.overwrite))

    out_image_name = str(args.image_name or "").strip() or image_path.name
    out_image_path = scene_dir / out_image_name
    if args.image_mode == "hardlink":
        _try_hardlink_or_copy(image_path, out_image_path)
    else:
        shutil.copy2(str(image_path), str(out_image_path))

    print(f"[OK] scene_dir = {scene_dir}")
    print(f"[OK] image = {out_image_path.name}")

    if args.dry_run:
        print("[DryRun] skip Qwen + Grounded-SAM2.")
        return

    raw_objects = _run_qwen_detect_objects(
        image_path=out_image_path,
        model_path=str(args.qwen_model),
        max_new_tokens=int(args.max_new_tokens),
        max_objects=int(args.max_objects),
        hf_offline=bool(args.hf_offline),
    )
    if not raw_objects:
        raise RuntimeError("Qwen returned no objects; abort.")

    used: set[str] = set()
    candidates: List[_ObjectCandidate] = []
    for obj in raw_objects:
        prompt = str(obj.get("prompt") or obj.get("name") or "").strip()
        raw_name = str(obj.get("name") or prompt or obj.get("id") or "object").strip()
        safe = _make_unique(_sanitize_name(raw_name), used)
        candidates.append(
            _ObjectCandidate(
                name=safe,
                prompt=prompt or raw_name or safe,
                is_occluded=bool(obj.get("is_occluded", False)),
            )
        )

    # If user only wants scene.json scaffolding.
    if not bool(args.with_masks):
        objects_out: List[Dict[str, Any]] = []
        for c in candidates:
            item: Dict[str, Any] = {
                "name": c.name,
                "mask": f"{str(args.mask_dir_name).strip().rstrip('/')}/{c.name}.png",
                "is_occluded": bool(c.is_occluded),
            }
            if not bool(args.no_seed):
                item["seed"] = int(args.seed)
            objects_out.append(item)

        with (scene_dir / "scene.json").open("w", encoding="utf-8") as f:
            json.dump({"image": out_image_path.name, "objects": objects_out}, f, ensure_ascii=False, indent=2)
        (scene_dir / str(args.mask_dir_name)).mkdir(parents=True, exist_ok=True)
        print(f"[OK] wrote scene.json (no masks): {scene_dir / 'scene.json'}")
        return

    out_mask_dir = scene_dir / str(args.mask_dir_name)
    kept = _run_grounded_sam2_segment(
        image_path=out_image_path,
        candidates=candidates,
        out_mask_dir=out_mask_dir,
        sam2_ckpt=Path(args.sam2_ckpt).expanduser().resolve(),
        sam2_config=Path(args.sam2_config).expanduser().resolve(),
        gdino_config=Path(args.gdino_config).expanduser().resolve(),
        gdino_ckpt=Path(args.gdino_ckpt).expanduser().resolve(),
        box_threshold=float(args.box_threshold),
        text_threshold=float(args.text_threshold),
        mask_height=int(args.mask_height),
        fail_policy=str(args.fail_policy),
        dump_preprocessed=bool(args.dump_preprocessed),
    )

    objects_out = []
    for c in kept:
        item = {
            "name": c.name,
            "mask": f"{str(args.mask_dir_name).strip().rstrip('/')}/{c.name}.png",
            "is_occluded": bool(c.is_occluded),
        }
        if not bool(args.no_seed):
            item["seed"] = int(args.seed)
        objects_out.append(item)

    scene_json_path = scene_dir / "scene.json"
    with scene_json_path.open("w", encoding="utf-8") as f:
        json.dump({"image": out_image_path.name, "objects": objects_out}, f, ensure_ascii=False, indent=2)

    print(f"[OK] wrote {scene_json_path}")
    print(f"[OK] masks_dir = {out_mask_dir}")


if __name__ == "__main__":
    main()
