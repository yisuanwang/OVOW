#!/usr/bin/env python
"""
只输入一张 RGB 场景图，让 Qwen3-VL 产出 label-only 的 scene.json。
与 qwen_build_scene_json.py 区别：
  - 只要求输出「物体类别标签」（label），不含颜色/材质/空间等描述词
  - 允许同类多实例：用 label 作为 name/prompt，id 自动加序号（chair_01, chair_02）

使用示例：
  conda activate qwen
  python Grounded_SAM2/qwen/qwen_build_scene_json_label_only.py \
    --scene-dir data_pose/scenes/scene_12 \
    --model Grounded_SAM2/qwen/model/Qwen3-VL-8B-Instruct
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


def find_single_image_file(scene_dir: Path) -> Optional[str]:
    """在目录下寻找唯一的 jpg/png/jpeg 文件，返回文件名。"""
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    candidates = [p.name for p in scene_dir.iterdir() if p.is_file() and p.suffix in exts]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) == 0:
        print(f"[ERROR] {scene_dir} 下未找到 jpg/png 图片")
    else:
        print(f"[ERROR] {scene_dir} 下存在多张图片 {candidates}，无法确定场景图像")
    return None


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """尽量从模型输出中提取 JSON。"""
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def build_prompt(max_objects: int) -> str:
    return (
        "You are a vision expert. Detect up to "
        f"{max_objects} distinct object instances in the image. "
        "OUTPUT ONLY object CATEGORY LABELS (nouns). "
        "NO colors, NO materials, NO size/shape words, NO spatial words (left/right/front/back/top/bottom), "
        "NO brand names, NO adjectives. "
        "If there are multiple instances of the same category, OUTPUT the label ONLY ONCE. "
        f"Do NOT exceed {max_objects} total labels. "
        "Return JSON ONLY in the form: {\"labels\": [\"chair\", \"table\"]}. "
        "Do NOT output object parts (wheels, tires, windows, etc.). "
        "Ignore background stuff (sky/road/grass/sea/clouds) unless it is the main subject."
    )


_STOP_WORDS = {
    # colors
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "black", "white",
    "brown", "gray", "grey", "gold", "silver", "beige", "tan",
    # materials
    "wood", "wooden", "metal", "plastic", "glass", "ceramic", "leather", "fabric",
    "cloth", "steel", "iron", "aluminum", "stone", "marble",
    # size/shape
    "small", "large", "big", "tiny", "round", "square", "rectangular", "circular",
    # spatial
    "left", "right", "front", "back", "top", "bottom", "upper", "lower", "center",
}


def normalize_label(text: str) -> str:
    """尽量去掉描述词，保留 label。"""
    t = text.strip().lower()
    # 替换分隔符为空格
    t = re.sub(r"[_\-]+", " ", t)
    # 去掉标点
    t = re.sub(r"[^\w\s]", " ", t)
    tokens = [tok for tok in t.split() if tok and tok not in _STOP_WORDS]
    cleaned = " ".join(tokens).strip()
    return cleaned or t


def slugify(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", "_", t).strip("_")
    return t or "obj"


def run_qwen_on_image(
    image_path: Path,
    model,
    processor,
    max_new_tokens: int,
    max_objects: int,
    max_per_label: int,
) -> Optional[List[str]]:
    image = Image.open(image_path).convert("RGB")
    prompt = build_prompt(max_objects)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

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

    trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]
    outputs = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    if not outputs:
        print("[ERROR] 模型没有返回内容")
        return None

    raw = outputs[0].strip()
    print("\n[RAW OUTPUT]")
    print(raw)

    parsed = extract_json(raw)

    labels: List[str] = []
    if parsed is None:
        # 容错：JSON 被截断时，尽量从文本中提取已完整输出的 label
        m = re.search(r'"labels"\s*:\s*\[', raw)
        sub = raw[m.end():] if m else raw
        labels = re.findall(r'"([^"]+)"', sub)
        labels = [x for x in labels if x.lower() != "labels"]
        if labels:
            print("[WARN] JSON 不完整，已从文本中提取 labels")
        else:
            print("[ERROR] 解析 JSON 失败")
            return None

    if not labels:
        if isinstance(parsed, dict) and isinstance(parsed.get("labels"), list):
            labels = [str(x) for x in parsed.get("labels", [])]
        elif isinstance(parsed, list):
            labels = [str(x) for x in parsed]
        elif isinstance(parsed, dict) and isinstance(parsed.get("objects"), list):
            # 兼容旧格式：如果意外返回 objects，尽量取 name/prompt
            for obj in parsed.get("objects", []):
                if isinstance(obj, dict):
                    labels.append(str(obj.get("name") or obj.get("prompt") or ""))
                elif isinstance(obj, str):
                    labels.append(obj)

    labels = [normalize_label(x) for x in labels if str(x).strip()]
    labels = [x for x in labels if x]

    # 去重（保留首次出现的顺序）
    uniq: List[str] = []
    seen = set()
    for lbl in labels:
        if lbl in seen:
            continue
        seen.add(lbl)
        uniq.append(lbl)

    # 硬性裁剪：总数上限
    if len(uniq) > max_objects:
        uniq = uniq[:max_objects]
        print(f"[WARN] labels 超出上限，已裁剪到 {len(uniq)} 条")
    return uniq


def build_objects_from_labels(labels: List[str]) -> List[Dict[str, Any]]:
    objects: List[Dict[str, Any]] = []
    counters = defaultdict(int)
    for label in labels:
        base = slugify(label)
        counters[base] += 1
        obj_id = f"{base}_{counters[base]:02d}"
        objects.append(
            {
                "id": obj_id,
                "name": label,
                "prompt": label,
                "is_occluded": False,
            }
        )
    return objects


def save_scene_json(
    scene_dir: Path,
    image_name: str,
    objects: List[Dict[str, Any]],
    mask_dir_name: str = "masks",
) -> Path:
    scene_json_path = scene_dir / "scene.json"
    # 给每个 object 生成默认 mask 路径（后续 SAM2 会写入/覆盖）
    for obj in objects:
        obj["mask"] = f"{mask_dir_name}/{obj['id']}.png"

    data = {
        "image": image_name,
        "objects": objects,
    }

    with scene_json_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return scene_json_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qwen3-VL 生成/更新 scene.json（label-only）"
    )
    parser.add_argument(
        "--scene-dir",
        type=Path,
        help="单个场景目录，内含一张场景 RGB 图",
    )
    parser.add_argument(
        "--scene-range",
        type=str,
        help='批量模式，形如 "1-4,6,8"（按 scene_{:02d} 命名）',
    )
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data_pose" / "scenes",
        help="场景根目录（默认 data_pose/scenes）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="Qwen3-VL 模型路径或 HF ID（默认本地 8B）",
    )
    parser.add_argument(
        "--max-objects",
        type=int,
        default=15,
        help="最多检测多少个物体（默认 15）",
    )
    parser.add_argument(
        "--max-per-label",
        type=int,
        default=5,
        help="每个 label 最多保留多少个实例（默认 5）",
    )
    parser.add_argument(
        "--keep-labels",
        type=str,
        default="",
        help="仅保留指定 labels（逗号分隔，如 chair,table）",
    )
    parser.add_argument(
        "--drop-labels",
        type=str,
        default="",
        help="过滤指定 labels（逗号分隔，如 floor,wall）",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="生成最大 tokens（默认 512）",
    )

    args = parser.parse_args()
    # 解析场景列表
    scene_dirs: List[Path] = []
    if args.scene_dir:
        scene_dirs = [args.scene_dir.resolve()]
    if args.scene_range:
        def parse_scene_spec(spec: str) -> List[int]:
            ids: List[int] = []
            for chunk in spec.split(","):
                chunk = chunk.strip()
                if not chunk:
                    continue
                if "-" in chunk:
                    a, b = chunk.split("-", 1)
                    start, end = int(a), int(b)
                    if end < start:
                        start, end = end, start
                    ids.extend(range(start, end + 1))
                else:
                    ids.append(int(chunk))
            return sorted(set(ids))

        for sid in parse_scene_spec(args.scene_range):
            scene_dirs.append(args.root_dir / f"scene_{sid:02d}")

    if not scene_dirs:
        raise ValueError("必须提供 --scene-dir 或 --scene-range")

    print(f"[INFO] 使用模型: {args.model}")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype="auto",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    processor = AutoProcessor.from_pretrained(args.model)

    for scene_dir in scene_dirs:
        if not scene_dir.is_dir():
            print(f"[WARN] scene 目录不存在，跳过: {scene_dir}")
            continue

        image_name = find_single_image_file(scene_dir)
        if image_name is None:
            continue
        image_path = scene_dir / image_name

        print(f"\n===== 处理 {scene_dir.name} =====")
        labels = run_qwen_on_image(
            image_path=image_path,
            model=model,
            processor=processor,
            max_new_tokens=args.max_new_tokens,
            max_objects=args.max_objects,
            max_per_label=args.max_per_label,
        )
        if not labels:
            print("[ERROR] 没有生成 labels，scene.json 不会写入")
            continue

        # 过滤 labels（按 normalize_label 规则）
        keep_set = {normalize_label(x) for x in (args.keep_labels or "").split(",") if x.strip()}
        drop_set = {normalize_label(x) for x in (args.drop_labels or "").split(",") if x.strip()}
        if keep_set:
            labels = [x for x in labels if normalize_label(x) in keep_set]
        if drop_set:
            labels = [x for x in labels if normalize_label(x) not in drop_set]
        if not labels:
            print("[WARN] 过滤后无 labels，scene.json 不会写入")
            continue

        objects = build_objects_from_labels(labels)
        scene_json_path = save_scene_json(scene_dir, image_name, objects)
        print(f"[OK] 已写入 {scene_json_path}")


if __name__ == "__main__":
    main()
