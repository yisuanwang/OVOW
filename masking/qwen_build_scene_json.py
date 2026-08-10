#!/usr/bin/env python
"""
只输入一张 RGB 场景图，让 Qwen3-VL 产出 scene.json（objects + prompt + is_occluded）。
此脚本不需要已有 mask，生成的每个 object 会带上默认 mask 路径：masks/{id}.png，供后续 SAM2 使用。

使用示例：
  conda activate qwen
  python Grounded_SAM2/qwen/qwen_build_scene_json.py \
    --scene-dir data_pose/scenes/scene_12 \
    --model Grounded_SAM2/qwen/model/Qwen3-VL-8B-Instruct
"""

import argparse
import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image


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


def build_prompt(max_objects: int, aggregate_threshold: int) -> str:
    return (
        "请分析给定图像用于语义分割任务。识别图中所有可见物体类别，并估计每个类别的实例数量。"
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
        "若角色持有装备，仅保留主体类别，不要单独输出装备或部件。"
        "9) 忽略背景与装饰：不要输出 sky/path/ground/wall/light/shadow/text/rune inscription 等环境或纹理标签。"
        "10) 若目标过小、严重模糊、边界不清、无法稳定分割，则不要输出。"
        f"最多输出 {max_objects} 个类别。"
        "禁止词汇：box, object, thing, item, container, shape。"
        "输出格式："
        "{\"objects\": [{\"name\": \"computer\", \"num\": 1, \"visual_description\": \"...\", "
        "\"is_occluded\": false, \"occluded_by\": []}]}"
    )


def _normalize_qwen_objects(raw_objects: List[Any]) -> List[Dict[str, Any]]:
    objects: List[Dict[str, Any]] = []

    def compress_prompt(text: str) -> str:
        """压缩为“形容词/空间词 + 核心名词”短语，去逗号/动词/介词，保持位置词如 top/bottom/left/right/front/back。"""
        stop_words = {
            "on", "in", "at", "by", "near", "next", "with", "holding",
            "above", "below", "under", "over", "between", "among",
            "sitting", "standing", "lying", "placed", "located", "is", "are",
        }
        text = text.split(".")[0]
        text = text.replace(",", " ").replace(";", " ").lower()
        tokens = [t for t in text.split() if t and t not in stop_words]
        return " ".join(tokens).strip()

    if raw_objects and all(isinstance(x, str) for x in raw_objects):
        tmp = []
        for i, phrase in enumerate(raw_objects):
            phrase = phrase.strip()
            if not phrase:
                continue
            tmp.append(
                {
                    "id": f"obj{i+1}",
                    "name": phrase,
                    "prompt": phrase,
                    "is_occluded": False,
                }
            )
        raw_objects = tmp

    for item in raw_objects:
        if not isinstance(item, dict):
            continue
        obj_id = str(item.get("id") or item.get("name") or "").strip()
        name = str(item.get("name") or obj_id).strip()
        prompt_txt = str(item.get("prompt") or name).strip()
        occ = item.get("is_occluded", False)
        if not obj_id:
            obj_id = f"obj{len(objects)+1}"

        prompt_txt = compress_prompt(prompt_txt)
        if prompt_txt:
            name = prompt_txt

        objects.append(
            {
                "id": obj_id,
                "name": name,
                "prompt": name,
                "is_occluded": bool(
                    str(occ).lower() in ("true", "yes", "y", "1", "是", "被遮挡")
                    if isinstance(occ, str)
                    else occ
                ),
            }
        )

    return objects


def _decode_chat_content(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if isinstance(item, dict):
                txt = item.get("text")
            else:
                txt = getattr(item, "text", None)
            if isinstance(txt, str) and txt.strip():
                chunks.append(txt.strip())
        return "\n".join(chunks).strip()
    return str(content).strip()


def _extract_completion_text(resp: Any) -> str:
    try:
        message = resp.choices[0].message
    except Exception:
        return ""
    content = getattr(message, "content", "")
    return _decode_chat_content(content)


def _encode_image_data_url(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    mime = mime_map.get(suffix, "image/jpeg")
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _parse_qwen_response(raw: str) -> Optional[List[Dict[str, Any]]]:
    print("\n[RAW OUTPUT]")
    print(raw)

    parsed = extract_json(raw)
    if parsed is None or "objects" not in parsed or not isinstance(parsed["objects"], list):
        print("[ERROR] 解析 JSON 失败或缺少 objects 字段")
        return None

    return _normalize_qwen_objects(parsed["objects"])


def run_qwen_on_image_local(
    image_path: Path,
    model: Any,
    processor: Any,
    max_new_tokens: int,
    max_objects: int,
    aggregate_threshold: int,
) -> Optional[List[Dict[str, Any]]]:
    import torch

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
    return _parse_qwen_response(raw)


def run_qwen_on_image_api(
    image_path: Path,
    client: Any,
    model_name: str,
    max_new_tokens: int,
    max_objects: int,
    aggregate_threshold: int,
) -> Optional[List[Dict[str, Any]]]:
    prompt = build_prompt(max_objects, aggregate_threshold)
    image_url = _encode_image_data_url(image_path)
    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        max_tokens=max_new_tokens,
        temperature=0.0,
    )
    raw = _extract_completion_text(resp)
    if not raw:
        print("[ERROR] API 没有返回内容")
        return None
    return _parse_qwen_response(raw)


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
        description="Qwen3-VL 生成/更新 scene.json（objects + prompt + is_occluded）"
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
        "--backend",
        type=str,
        default="api",
        choices=("api", "local"),
        help="Qwen 后端：api（默认）或 local",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="Qwen3-VL 本地模型路径或 HF ID（backend=local 时使用）",
    )
    parser.add_argument(
        "--qwen-api-model",
        type=str,
        default="qwen3.5-plus",
        help="Qwen API 模型名（backend=api 时使用）",
    )
    parser.add_argument(
        "--qwen-api-base-url",
        type=str,
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        help="DashScope OpenAI-compatible base URL（backend=api 时使用）",
    )
    parser.add_argument(
        "--qwen-api-key-env",
        type=str,
        default="DASHSCOPE_API_KEY",
        help="存放 API key 的环境变量名（backend=api 时使用）",
    )
    parser.add_argument(
        "--max-objects",
        type=int,
        default=10,
        help="最多检测多少个物体（默认 10）",
    )
    parser.add_argument(
        "--aggregate-threshold",
        type=int,
        default=10,
        help="类别聚合阈值，超过时使用整体类别名（默认 10）",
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

    model = None
    processor = None
    client = None
    if args.backend == "local":
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        print(f"[INFO] 使用本地模型: {args.model}")
        model = AutoModelForImageTextToText.from_pretrained(
            args.model,
            dtype="auto",
            device_map="auto" if torch.cuda.is_available() else None,
        )
        processor = AutoProcessor.from_pretrained(args.model)
    else:
        try:
            from openai import OpenAI  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "当前环境缺少 openai SDK，无法使用 API 模式。"
            ) from exc

        api_key = os.getenv(args.qwen_api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"缺少 API key，请设置环境变量：{args.qwen_api_key_env}"
            )
        print(f"[INFO] 使用 API 模型: {args.qwen_api_model}")
        print(f"[INFO] API base URL: {args.qwen_api_base_url}")
        client = OpenAI(api_key=api_key, base_url=args.qwen_api_base_url)

    for scene_dir in scene_dirs:
        if not scene_dir.is_dir():
            print(f"[WARN] scene 目录不存在，跳过: {scene_dir}")
            continue

        image_name = find_single_image_file(scene_dir)
        if image_name is None:
            continue
        image_path = scene_dir / image_name

        print(f"\n===== 处理 {scene_dir.name} =====")
        if args.backend == "local":
            objects = run_qwen_on_image_local(
                image_path=image_path,
                model=model,
                processor=processor,
                max_new_tokens=args.max_new_tokens,
                max_objects=args.max_objects,
                aggregate_threshold=args.aggregate_threshold,
            )
        else:
            objects = run_qwen_on_image_api(
                image_path=image_path,
                client=client,
                model_name=args.qwen_api_model,
                max_new_tokens=args.max_new_tokens,
                max_objects=args.max_objects,
                aggregate_threshold=args.aggregate_threshold,
            )
        if not objects:
            print("[ERROR] 没有生成 objects，scene.json 不会写入")
            continue

        scene_json_path = save_scene_json(scene_dir, image_name, objects)
        print(f"[OK] 已写入 {scene_json_path}")


if __name__ == "__main__":
    main()
