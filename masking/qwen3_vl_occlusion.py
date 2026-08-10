#!/usr/bin/env python
"""
简单的 Qwen3-VL 推理脚本：
给定一张图片，识别主要物体类别，并判断是否被遮挡。

依赖：
  - transformers>=4.57.0
  - torch>=2.6.0（建议）

模型：
  默认使用 Qwen/Qwen3-VL-8B-Instruct，你也可以通过 --model 指定本地路径或其他 HF ID。

示例：
  conda activate qwen
  python qwen3_vl_occlusion.py --image /path/to/image.jpg
"""

import argparse
import json
import os
import re
from typing import Any, Dict, Optional

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


def build_messages(image: Image.Image) -> list:
    """构造 Qwen3-VL 所需的 messages 格式输入。"""

    prompt = (
        "你是一个视觉检测专家。请识别图像中的主要物体类别，并判断该物体是否被其他物体遮挡。"
        '请只输出一个 JSON，格式如下：'
        '{"category": "类别名称", "occluded": true 或 false, "occlusion_reason": "简要中文说明"}。'
        "不要输出任何多余的文字。"
    )

    messages = [
        {
            "role": "user",
            "content": [
                # 直接传入 PIL.Image 对象，由 AutoProcessor 处理多模态输入
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    return messages


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """
    从模型输出中尽量提取 JSON。
    如果失败，返回 None。
    """
    # 先直接尝试整体解析
    try:
        return json.loads(text)
    except Exception:
        pass

    # 尝试用正则截取第一个 {...} 片段再解析
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None

    candidate = match.group(0)
    try:
        return json.loads(candidate)
    except Exception:
        return None


def run_inference(
    image_path: str,
    model_name_or_path: str = "Qwen/Qwen3-VL-8B-Instruct",
    max_new_tokens: int = 128,
) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"找不到图片文件: {image_path}")

    print(f"[INFO] 使用模型: {model_name_or_path}")
    print(f"[INFO] 输入图片: {os.path.abspath(image_path)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] 推理设备: {device}")

    model = AutoModelForImageTextToText.from_pretrained(
        model_name_or_path,
        dtype="auto",
        device_map="auto" if device == "cuda" else None,
    )
    processor = AutoProcessor.from_pretrained(model_name_or_path)

    # 加载图像并转为 RGB
    image = Image.open(image_path).convert("RGB")

    messages = build_messages(image)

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
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    if not output_texts:
        print("[ERROR] 模型没有返回任何内容")
        return None

    raw_output = output_texts[0].strip()
    print("\n[RAW OUTPUT]")
    print(raw_output)

    parsed = extract_json(raw_output)
    if parsed is None:
        print("\n[WARN] 未能稳定解析为 JSON，以上是模型原始输出。")
        return None

    print("\n[PARSED RESULT]")
    print(json.dumps(parsed, ensure_ascii=False, indent=2))
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 Qwen3-VL 进行物体类别与遮挡判断的小脚本",
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="输入图片路径",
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
        help="生成的最大 token 数（默认：128）",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(
        image_path=args.image,
        model_name_or_path=args.model,
        max_new_tokens=args.max_new_tokens,
    )
