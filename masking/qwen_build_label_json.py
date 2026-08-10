#!/usr/bin/env python
"""
只输入一张 RGB 场景图，让 Qwen3-VL 产出 label.json（只包含物体类别标签）。

使用示例：
  conda activate qwen
  python Grounded_SAM2/qwen/qwen_build_label_json.py \
    --scene-dir data_pose/scenes/scene_12 \
    --model Grounded_SAM2/qwen/model/Qwen3-VL-8B-Instruct
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


def find_single_image_file(scene_dir: Path) -> Optional[str]:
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
    try:
        return json.loads(text)
    except Exception:
        pass
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        try:
            return json.loads(fence.group(1))
        except Exception:
            pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def build_prompt(max_objects: int, aggregate_threshold: int) -> str:
    return (
        "请分析图片用于语义分割任务。识别图中所有可见物体类别，并估计每个类别的实例数量。"
        "输出 JSON，且只输出 JSON。"
        "规则："
        "1) 特异性优先：使用最具体的功能性名称（如 computer/car），禁止通用词。"
        "2) 互斥性：不要输出包含关系或部件词（如 person 与 clothes/hand）。"
        "3) name 必须是英文、小写、单数名词；形容词仅放在 visual_description。"
        "4) 每个类别只输出一次，附带你检测到的该类别实例数量 num（整数>=1）。"
        f"5) 如果某类别数量 > {aggregate_threshold}，请用整体类别名替代并将 num=1（如 tree→forest，person→crowd，building→building_complex）。"
        "6) 遮挡检测：若被其他物体遮挡面积明显(>10%)，is_occluded=true；否则 false。"
        "7) occluded_by 只能填列表中已有的 name；否则留空数组。"
        "8) 严禁部件级标签：不要输出 hair/head/face/hand/arm/leg 等人体部件；"
        "若角色持有装备，仅保留主体类别（如 elf），不要单独输出 armor/sword。"
        "9) 忽略背景与装饰：不要输出 sky/path/ground/wall/light/shadow/text/rune inscription 等环境或纹理标签。"
        "10) 若场景只有一个核心主体，只输出这一个主体类别（例如 elf）。"
        f"最多输出 {max_objects} 个类别。"
        "禁止词汇：box, object, thing, item, container, shape。"
        "JSON 格式："
        "{\"objects\": [{\"name\": \"computer\", \"num\": , "
        "\"visual_description\": \"...\", \"is_occluded\": false, \"occluded_by\": []}]}"
    )


_STOP_WORDS = {
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "black", "white",
    "brown", "gray", "grey", "gold", "silver", "beige", "tan",
    "wood", "wooden", "metal", "plastic", "glass", "ceramic", "leather", "fabric",
    "cloth", "steel", "iron", "aluminum", "stone", "marble",
    "small", "large", "big", "tiny", "round", "square", "rectangular", "circular",
    "left", "right", "front", "back", "top", "bottom", "upper", "lower", "center",
}
_BANNED_LABELS = {"box", "object", "thing", "item", "container", "shape"}
_STOP_WORDS.update(_BANNED_LABELS)
_RESERVED_LABELS = {
    "objects",
    "object",
    "labels",
    "label",
    "name",
    "num",
    "count",
    "instances",
    "visual description",
    "visual_description",
    "description",
    "desc",
    "is occluded",
    "is_occluded",
    "occluded by",
    "occluded_by",
    "category",
    "categories",
}

_AGGREGATE_MAP = {
    "tree": "forest",
    "trees": "forest",
    "person": "crowd",
    "people": "crowd",
    "building": "building_complex",
    "buildings": "building_complex",
    "house": "housing_complex",
    "houses": "housing_complex",
}


def normalize_label(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"[_\-]+", " ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    tokens = [tok for tok in t.split() if tok and tok not in _STOP_WORDS]
    cleaned = " ".join(tokens).strip()
    if cleaned in _BANNED_LABELS or cleaned in _RESERVED_LABELS:
        return ""
    if not cleaned:
        return "" if t in _BANNED_LABELS else t
    return cleaned


def _as_int(value: Any, default: int = 1) -> int:
    try:
        v = int(value)
    except Exception:
        return default
    return v


def _parse_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "yes", "y", "1", "是", "被遮挡"):
            return True
        if v in ("false", "no", "n", "0", "否", "未遮挡"):
            return False
    return None


def parse_objects_from_text(raw: str) -> List[Dict[str, Any]]:
    objects: List[Dict[str, Any]] = []

    # First try to recover from JSON-like text: extract "name" and optional "num"
    name_matches = list(re.finditer(r'"name"\s*:\s*"([^"]+)"', raw, flags=re.IGNORECASE))
    if name_matches:
        for idx, m in enumerate(name_matches):
            name = m.group(1).strip()
            start = m.end()
            end = name_matches[idx + 1].start() if idx + 1 < len(name_matches) else len(raw)
            chunk = raw[start:end]
            num_match = re.search(r'"num"\s*:\s*(\d+)', chunk, flags=re.IGNORECASE)
            obj: Dict[str, Any] = {"name": name}
            if num_match:
                obj["num"] = num_match.group(1)
            objects.append(obj)
        return objects

    # Fallback: parse line-based text
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    current: Dict[str, Any] = {}

    def flush():
        nonlocal current
        if current.get("name"):
            objects.append(current)
        current = {}

    for line in lines:
        line = re.sub(r"^\s*[-*\d\.\)\]]+\s*", "", line)
        line = line.strip()
        if not line:
            continue

        m = re.match(r"(?i)^(name|label|类别|名称)\s*[:：]\s*(.+)$", line)
        if m:
            flush()
            current["name"] = m.group(2).strip().strip('"')
            continue

        m = re.match(r"(?i)^(num|count|instances|数量)\s*[:：]\s*(.+)$", line)
        if m:
            current["num"] = m.group(2).strip().strip('"')
            continue

        m = re.match(r"(?i)^(visual_description|visual description|desc|description|描述)\s*[:：]\s*(.+)$", line)
        if m:
            current["visual_description"] = m.group(2).strip().strip('"')
            continue

        m = re.match(r"(?i)^(is_occluded|is occluded|occluded|被遮挡)\s*[:：]\s*(.+)$", line)
        if m:
            current["is_occluded"] = m.group(2).strip().strip('"')
            continue

        m = re.match(r"(?i)^(occluded_by|occluded by|遮挡者)\s*[:：]\s*(.+)$", line)
        if m:
            current["occluded_by"] = m.group(2).strip().strip('"')
            continue

        m = re.match(r"^\d+\s*[\.\)]\s*([a-zA-Z][\w\s\-]+)(?:\s*\(?(?:num|count)\s*=?\s*(\d+)\)?)?$", line)
        if m:
            flush()
            current["name"] = m.group(1).strip()
            if m.group(2):
                current["num"] = m.group(2).strip()
            continue

    flush()
    return objects


def run_qwen_on_image(
    image_path: Path,
    model,
    processor,
    max_new_tokens: int,
    max_objects: int,
    max_count_per_label: int,
    aggregate_threshold: int,
) -> Optional[Dict[str, Any]]:
    image = Image.open(image_path).convert("RGB")
    prompt = build_prompt(max_objects, aggregate_threshold)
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

    items: List[Any] = []
    if parsed is None:
        parsed_objs = parse_objects_from_text(raw)
        if parsed_objs:
            print("[WARN] JSON 解析失败，已从文本解析 objects")
            items = parsed_objs
        else:
            # 容错：JSON 被截断时，尽量从文本中提取已完整输出的 label
            m = re.search(r'"labels"\s*:\s*\[', raw)
            sub = raw[m.end():] if m else raw
            labels = re.findall(r'"([^"]+)"', sub)
            labels = [x for x in labels if x.lower() != "labels"]
            if labels:
                print("[WARN] JSON 不完整，已从文本中提取 labels")
                items = labels
            else:
                print("[ERROR] 解析 JSON 失败")
                return None
    else:
        if isinstance(parsed, dict):
            if isinstance(parsed.get("objects"), list):
                items = parsed.get("objects", [])
            elif isinstance(parsed.get("labels"), list):
                items = parsed.get("labels", [])
        elif isinstance(parsed, list):
            items = parsed

    if not items:
        print("[ERROR] 未获取到任何 objects/labels")
        return None

    label_order: List[str] = []
    label_counts: Dict[str, int] = {}
    label_desc: Dict[str, str] = {}
    label_occluded: Dict[str, bool] = {}
    label_occluded_by: Dict[str, List[str]] = {}

    for item in items:
        if isinstance(item, dict):
            name_raw = str(
                item.get("name")
                or item.get("label")
                or item.get("prompt")
                or item.get("category")
                or ""
            ).strip()
            num_raw = (
                item.get("num")
                or item.get("count")
                or item.get("instances")
                or item.get("instance_count")
            )
            desc = str(item.get("visual_description") or item.get("desc") or "").strip()
            occ = item.get("is_occluded", False)
            occ_by = item.get("occluded_by", [])
        else:
            name_raw = str(item).strip()
            num_raw = None
            desc = ""
            occ = False
            occ_by = []

        name = normalize_label(name_raw)
        if not name or name in _RESERVED_LABELS:
            continue

        num = _as_int(num_raw, default=1)
        if num <= 0:
            continue

        if aggregate_threshold > 0 and num > aggregate_threshold:
            if name in _AGGREGATE_MAP:
                name = _AGGREGATE_MAP[name]
            else:
                name = f"{name}_group"
            num = 1
        elif max_count_per_label > 0 and num > max_count_per_label:
            num = max_count_per_label

        if name not in label_counts:
            label_order.append(name)
            label_counts[name] = num
        else:
            label_counts[name] = max(label_counts[name], num)

        if desc and name not in label_desc:
            label_desc[name] = desc

        occ_val = _parse_bool(occ)
        if occ_val:
            label_occluded[name] = True

        if isinstance(occ_by, list):
            label_occluded_by.setdefault(name, [])
            label_occluded_by[name].extend([str(x) for x in occ_by if str(x).strip()])

    if len(label_order) > max_objects:
        label_order = label_order[:max_objects]
        print(f"[WARN] labels 超出上限，已裁剪到 {len(label_order)} 条")

    objects_out: List[Dict[str, Any]] = []
    for name in label_order:
        obj: Dict[str, Any] = {
            "name": name,
            "num": int(label_counts.get(name, 1)),
        }
        if name in label_desc:
            obj["visual_description"] = label_desc[name]
        if label_occluded.get(name, False):
            obj["is_occluded"] = True
        if name in label_occluded_by:
            obj["occluded_by"] = label_occluded_by[name]
        objects_out.append(obj)

    return {
        "labels": label_order,
        "label_counts": {k: int(v) for k, v in label_counts.items() if k in label_order},
        "objects": objects_out,
    }


def save_label_json(
    scene_dir: Path,
    image_name: str,
    labels: List[str],
    label_counts: Optional[Dict[str, int]] = None,
    objects: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    label_json_path = scene_dir / "label.json"
    data = {
        "image": image_name,
        "labels": labels,
    }
    if label_counts:
        data["label_counts"] = label_counts
    if objects:
        data["objects"] = objects
    with label_json_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return label_json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-VL 生成 label.json（label-only）")
    parser.add_argument("--scene-dir", type=Path, help="单个场景目录，内含一张场景 RGB 图")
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
        default="@CKPTS@/public_ckpts/model/Qwen3-VL-32B-Instruct",
        help="Qwen3-VL 模型路径或 HF ID（默认本地 32B）",
    )
    parser.add_argument("--max-objects", type=int, default=15, help="最多检测多少个物体（默认 15）")
    parser.add_argument(
        "--max-count-per-label",
        type=int,
        default=20,
        help="单个类别允许的最大实例数，超出则自动压缩或聚合（默认 20）",
    )
    parser.add_argument(
        "--aggregate-threshold",
        type=int,
        default=10,
        help="某类别数量超过阈值时合并为整体类别并将 num=1（默认 10）",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512, help="生成最大 tokens（默认 512）")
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

    args = parser.parse_args()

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

    keep_set = {normalize_label(x) for x in (args.keep_labels or "").split(",") if x.strip()}
    drop_set = {normalize_label(x) for x in (args.drop_labels or "").split(",") if x.strip()}

    for scene_dir in scene_dirs:
        if not scene_dir.is_dir():
            print(f"[WARN] scene 目录不存在，跳过: {scene_dir}")
            continue

        image_name = find_single_image_file(scene_dir)
        if image_name is None:
            continue
        image_path = scene_dir / image_name

        print(f"\n===== 处理 {scene_dir.name} =====")
        result = run_qwen_on_image(
            image_path=image_path,
            model=model,
            processor=processor,
            max_new_tokens=args.max_new_tokens,
            max_objects=args.max_objects,
            max_count_per_label=args.max_count_per_label,
            aggregate_threshold=args.aggregate_threshold,
        )
        if not result:
            print("[ERROR] 没有生成 labels，label.json 不会写入")
            continue

        labels = result.get("labels", [])
        label_counts = result.get("label_counts", {})
        objects = result.get("objects", [])

        if keep_set:
            labels = [x for x in labels if normalize_label(x) in keep_set]
        if drop_set:
            labels = [x for x in labels if normalize_label(x) not in drop_set]
        if not labels:
            print("[WARN] 过滤后无 labels，label.json 不会写入")
            continue
        if label_counts:
            label_counts = {k: v for k, v in label_counts.items() if k in set(labels)}
        if objects:
            objects = [o for o in objects if normalize_label(o.get("name", "")) in set(labels)]

        label_json_path = save_label_json(
            scene_dir,
            image_name,
            labels,
            label_counts=label_counts,
            objects=objects,
        )
        print(f"[OK] 已写入 {label_json_path}")


if __name__ == "__main__":
    main()
