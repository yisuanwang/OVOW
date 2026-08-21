#!/usr/bin/env python
"""
批量读取 data_pose/scenes 下的若干 scene 的图片，
调用 Qwen3-VL-8B-Instruct 判断各物体是否被遮挡，
并回写各自的 scene.json 中的 is_occluded 字段。

约定：
  - scene 目录形如：data_pose/scenes/scene_01, scene_02, ...
  - 每个 scene_xx/scene.json 结构类似：
        {
          "image": "image.png",
          "objects": [
            {"name": "object_a", "mask": "masks/object_a.png", "is_occluded": false, ...},
            ...
          ]
        }

我们会提示 Qwen 按照 objects 里的 name 输出：
    {"objects": [{"name": "...", "is_occluded": true/false}, ...]}
然后把 is_occluded 写回 scene.json。

示例用法（在仓库根目录下）：
  conda activate qwen
  python Grounded_SAM2/qwen/update_scene_occlusion_with_qwen.py \
    --scene-range 1-4 \
    --model @MASKING_DIR@/model/Qwen3-VL-8B-Instruct
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """从模型输出中尽量提取 JSON。失败则返回 None。"""
    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None

    candidate = match.group(0)
    try:
        return json.loads(candidate)
    except Exception:
        return None


def parse_scene_range(range_str: str) -> List[int]:
    """
    解析类似 "1-1" / "1-4" 的字符串为场景编号列表。
    例如：
      "1-1" -> [1]
      "1-4" -> [1, 2, 3, 4]
      "3"   -> [3]
    """
    range_str = range_str.strip()
    if "-" in range_str:
        start_str, end_str = range_str.split("-", 1)
        start = int(start_str)
        end = int(end_str)
    else:
        start = end = int(range_str)

    if start > end:
        start, end = end, start

    return list(range(start, end + 1))


def find_single_image_file(scene_dir: Path) -> Optional[str]:
    """
    在 scene 目录下查找唯一的一张图片（jpg/png/jpeg）。
    返回文件名（不含路径）。如未找到或不唯一，返回 None。
    """
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    candidates = [p.name for p in scene_dir.iterdir() if p.is_file() and p.suffix in exts]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) == 0:
        print(f"[WARN] {scene_dir} 下没有 jpg/png 图片")
    else:
        print(f"[WARN] {scene_dir} 下发现多于一张图片 {candidates}，无法自动确定场景图像")
    return None


def ensure_scene_json(scene_dir: Path) -> bool:
    """
    保证 scene_XX 目录下存在一个合法的 scene.json：
      - 若不存在，则根据唯一图片自动创建：
            { "image": "<唯一图片>", "objects": [] }
      - 若存在：
            - 若 image 字段缺失或指向的文件不存在，而目录下有唯一图片，则自动修正为该图片
            - 若 objects 缺失，则补为 []
    返回 True 表示 scene.json 可用；False 表示失败（例如找不到唯一图片）。
    """
    scene_json_path = scene_dir / "scene.json"

    if not scene_json_path.is_file():
        # 自动创建
        img_name = find_single_image_file(scene_dir)
        if img_name is None:
            print(f"[ERROR] 无法为 {scene_dir} 自动创建 scene.json（找不到唯一图片）")
            return False
        data = {"image": img_name, "objects": []}
        with scene_json_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[OK] 已自动创建 scene.json: {scene_json_path}，image={img_name}")
        return True

    # 若已存在，则检查 image 字段是否指向存在的图片
    with scene_json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    img_name = data.get("image")
    img_path = scene_dir / img_name if img_name else None
    if img_path is None or not img_path.is_file():
        auto_img = find_single_image_file(scene_dir)
        if auto_img is not None:
            data["image"] = auto_img
            print(
                f"[INFO] 修正 {scene_json_path} 中的 image 字段为目录下唯一图片: {auto_img}"
            )
        else:
            print(
                f"[ERROR] {scene_json_path} 中 image 无效，且目录下无法唯一确定图片，跳过该 scene"
            )
            return False

    if "objects" not in data or not isinstance(data["objects"], list):
        data["objects"] = []

    with scene_json_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return True


def compute_bbox_from_mask(mask_img: Image.Image) -> Optional[Tuple[int, int, int, int]]:
    """从 mask 图像中计算非零区域的包围盒 (x_min, y_min, x_max, y_max)。"""
    arr = np.array(mask_img)
    if arr.ndim == 3:
        # 若为三通道，取任意一通道作为 mask
        arr = arr[..., 0]
    ys, xs = np.nonzero(arr)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    return x_min, y_min, x_max, y_max


def build_single_object_messages(image: Image.Image, object_name: str) -> list:
    """构造针对单个物体的多模态提示。"""
    prompt = (
        "你是一个视觉理解与遮挡检测专家。"
        f"请只关注这张裁剪图像中的物体：{object_name}。"
        "判断该物体是否被其他物体部分遮挡。"
        '只输出一个 JSON，不要输出任何其他文字。'
        'JSON 格式严格为：{"is_occluded": true 或 false}。'
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    return messages


def infer_occlusion_for_object(
    model,
    processor,
    full_image: Image.Image,
    object_name: str,
    mask_path: Path,
    max_new_tokens: int = 64,
) -> Optional[bool]:
    """
    针对单个物体，利用其 mask 在原图上裁剪出局部区域，
    然后让 Qwen 判断该物体是否被遮挡。
    """
    if not mask_path.is_file():
        print(f"[WARN] 找不到 mask 文件: {mask_path}")
        return None

    mask_img = Image.open(mask_path).convert("L")
    bbox = compute_bbox_from_mask(mask_img)
    if bbox is None:
        print(f"[WARN] mask 中没有有效像素: {mask_path}")
        return None

    x_min, y_min, x_max, y_max = bbox
    # +1 是因为 crop 的右下角坐标是开区间
    cropped = full_image.crop((x_min, y_min, x_max + 1, y_max + 1))

    messages = build_single_object_messages(cropped, object_name)

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]
    output_texts = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    if not output_texts:
        print(f"[ERROR] 模型没有返回内容（物体：{object_name}, mask: {mask_path.name}）")
        return None

    raw_output = output_texts[0].strip()
    print(f"\n[RAW OUTPUT] object={object_name}, mask={mask_path.name}")
    print(raw_output)

    parsed = extract_json(raw_output)
    if parsed is None:
        print(f"[WARN] 未能解析 JSON，跳过该物体: {object_name}, mask={mask_path.name}")
        return None

    # 支持 {"is_occluded": bool} 或 {"occluded": bool}
    val = None
    if isinstance(parsed, dict):
        if "is_occluded" in parsed:
            val = parsed["is_occluded"]
        elif "occluded" in parsed:
            val = parsed["occluded"]

    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        lower = val.strip().lower()
        return lower in ("true", "yes", "y", "1", "是", "被遮挡")

    print(f"[WARN] 解析结果中没有有效的 is_occluded 字段，跳过该物体: {object_name}")
    return None


def update_scene_json_with_model(
    model,
    processor,
    scene_dir: Path,
    max_new_tokens: int = 64,
) -> None:
    """
    针对单个 scene，逐物体调用 Qwen：
      - 针对每个 object 的 mask 在原图上裁剪局部图像
      - 让 Qwen 判断该物体是否被遮挡
      - 将结果写回 scene.json 中对应 object 的 is_occluded 字段
    这样即使有多个同名物体（如多本书），也能分别判断。
    """
    scene_json_path = scene_dir / "scene.json"
    with scene_json_path.open("r", encoding="utf-8") as f:
        scene_data = json.load(f)

    image_name = scene_data.get("image")
    if not image_name:
        print(f"[WARN] scene.json 中没有 image 字段，跳过: {scene_json_path}")
        return

    image_path = scene_dir / image_name
    if not image_path.is_file():
        print(f"[WARN] 找不到场景图片 {image_path}，跳过")
        return

    full_image = Image.open(image_path).convert("RGB")

    changed = False
    for idx, obj in enumerate(scene_data.get("objects", [])):
        name = obj.get("name")
        mask_rel = obj.get("mask")
        if not name or not mask_rel:
            print(f"[WARN] 对象缺少 name 或 mask 字段，跳过: index={idx}")
            continue

        mask_path = scene_dir / mask_rel
        occ = infer_occlusion_for_object(
            model=model,
            processor=processor,
            full_image=full_image,
            object_name=name,
            mask_path=mask_path,
            max_new_tokens=max_new_tokens,
        )
        if occ is None:
            continue

        old_val = obj.get("is_occluded")
        new_val = bool(occ)
        if old_val != new_val:
            obj["is_occluded"] = new_val
            changed = True

    if changed:
        with scene_json_path.open("w", encoding="utf-8") as f:
            json.dump(scene_data, f, ensure_ascii=False, indent=2)
        print(f"[OK] 已更新 {scene_json_path}")
    else:
        print(f"[INFO] {scene_json_path} 无需更新（Qwen 结果与原标注一致）")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="批量使用 Qwen3-VL 更新 --root-dir 下各 scene.json 的 is_occluded 字段",
    )
    parser.add_argument(
        "--scene-range",
        type=str,
        required=True,
        help='场景编号范围，例如 "1-1" 表示 scene_01，"1-4" 表示 scene_01 到 scene_04',
    )
    # 默认 root 为仓库根下的 data_pose/scenes；发布包未含此目录，请用 --root-dir 指定
    default_root = (
        Path(__file__).resolve().parents[2] / "data_pose" / "scenes"
    )
    parser.add_argument(
        "--root-dir",
        type=str,
        default=str(default_root),
        help=f"scenes 根目录（默认：{default_root})",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="模型名称或本地路径（默认：Qwen/Qwen3-VL-8B-Instruct）",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="每个场景生成的最大 token 数（默认：128）",
    )

    args = parser.parse_args()

    root_dir = Path(args.root_dir).expanduser().resolve()
    if not root_dir.is_dir():
        raise FileNotFoundError(f"root-dir 不存在: {root_dir}")

    scene_ids = parse_scene_range(args.scene_range)
    scene_dirs = [root_dir / f"scene_{sid:02d}" for sid in scene_ids]

    print(f"[INFO] 使用模型: {args.model}")
    print(f"[INFO] scenes 根目录: {root_dir}")
    print("[INFO] 将处理如下 scenes:")
    for d in scene_dirs:
        print(f"  - {d.name}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 推理设备: {device}")

    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype="auto",
        device_map="auto" if device == "cuda" else None,
    )
    processor = AutoProcessor.from_pretrained(args.model)

    for scene_dir in scene_dirs:
        if not scene_dir.is_dir():
            print(f"[WARN] scene 目录不存在，跳过: {scene_dir}")
            continue

        # 确保每个 scene 目录下都有合法的 scene.json，并且 image 指向真实存在的场景图片
        if not ensure_scene_json(scene_dir):
            print(f"[WARN] 无法为 {scene_dir} 准备有效的 scene.json，跳过该 scene")
            continue

        print(f"\n===== 处理 {scene_dir.name} =====")
        update_scene_json_with_model(
            model=model,
            processor=processor,
            scene_dir=scene_dir,
            max_new_tokens=args.max_new_tokens,
        )


if __name__ == "__main__":
    main()
