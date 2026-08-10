#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
_GSAM_ROOT = _THIS_DIR.parent
_REPO_ROOT = _GSAM_ROOT.parent
_SAM3_ROOT = _REPO_ROOT / "sam3"
sys.path.insert(0, str(_THIS_DIR))
sys.path.insert(0, str(_GSAM_ROOT))
sys.path.insert(0, str(_SAM3_ROOT))

from qwen_sam3_video_masks import (  # type: ignore
    DEFAULT_QWEN_API_MODEL,
    DEFAULT_QWEN_API_MODEL_LIST,
    _build_qwen_api_model_candidates,
    _extract_json_payload,
    _merge_labels,
    _run_qwen_api_chat_with_fallback,
    _safe_id,
    _simple_normalize,
)


def _resolve_path_arg(raw: Path | str, base: Path) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = (base / path).resolve()
    return path


def _parse_csv_set(raw: str) -> set[str]:
    items = [_simple_normalize(x) for x in str(raw or "").split(",")]
    return {x for x in items if x}


def _load_scene_json_image(scene_dir: Path) -> Optional[Path]:
    scene_json_path = scene_dir / "scene.json"
    if not scene_json_path.is_file():
        return None
    try:
        payload = json.loads(scene_json_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    image_name = str(payload.get("image") or "").strip()
    if not image_name:
        return None
    image_path = (scene_dir / image_name).resolve()
    return image_path if image_path.is_file() else None


def _find_single_image(scene_dir: Path) -> Path:
    scene_json_image = _load_scene_json_image(scene_dir)
    if scene_json_image is not None:
        return scene_json_image

    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    candidates = sorted(p.resolve() for p in scene_dir.iterdir() if p.is_file() and p.suffix in exts)
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly one scene image in {scene_dir}, found {len(candidates)}")
    return candidates[0]


def _image_info(image_path: Path) -> Tuple[int, int]:
    with Image.open(image_path) as image:
        return int(image.width), int(image.height)


def _labels_json_path(output_root: Path, scene_name: str, explicit_path: Optional[Path]) -> Path:
    if explicit_path is not None:
        return explicit_path.expanduser().resolve()
    return (output_root / "metadata" / f"{scene_name}_labels.json").resolve()


def _summary_json_path(output_root: Path, scene_name: str) -> Path:
    return (output_root / "metadata" / f"{scene_name}_mask_summary.json").resolve()


def _pipeline_config_path(output_root: Path, scene_name: str) -> Path:
    return (output_root / "recon_ready" / scene_name / "pipeline_config.json").resolve()


_RESERVED_LABELS = {
    "object",
    "objects",
    "label",
    "labels",
    "name",
    "num",
    "number",
    "count",
    "visual description",
    "visual_description",
    "description",
    "reason",
    "category",
    "categories",
    "is occluded",
    "is_occluded",
    "occluded by",
    "occluded_by",
}


def _build_qwen_single_image_prompt(max_objects: int, aggregate_threshold: int) -> str:
    return (
        "请分析给定图像。"
        "识别可见物体类别。"
        "该单图任务服务于近景物体重建，请只保留用户真正拍摄和想重建的主体物体。"
        "输出 JSON，且只输出 JSON。"
        "规则："
        "1) 特异性优先：使用最具体的功能性名称（如 computer/car），禁止通用词。"
        "2) 互斥性：不要输出包含关系或部件词（如 person 与 clothes/hand）。"
        "3) name 必须是英文、小写、单数名词；形容词仅放在 visual_description。"
        "4) 每个类别只输出一次，并给出简短 reason。"
        f"5) 如果某类别数量 > {aggregate_threshold}，请用整体类别名替代并将 num=1（如 tree→forest，person→crowd，building→building_complex）。"
        "6) 遮挡检测：若被其他物体遮挡面积明显(>10%)，is_occluded=true；否则 false。"
        "7) occluded_by 只能填列表中已有的 name；否则留空数组。"
        "8) 严禁部件级标签：不要输出 hair/head/face/hand/arm/leg 等人体部件；"
        "若角色持有装备，仅保留主体类别（如 elf），不要单独输出 armor/sword。"
        "9) 主体优先：只输出近景中明确作为拍摄主体、位于中心关注区域、适合单独重建的物体。"
        "10) 忽略陪衬与边缘物：位于画面边缘/角落、明显不在中心关注区域、只露出一小部分、或只是场景陪衬的物体不要输出，即使它清晰可见。"
        "11) 忽略大型承载平面：如果 table/desk/floor/counter/shelf 只是用于承载主体或作为背景结构，而不是本次拍摄主体，则不要输出。"
        "12) 忽略背景与装饰：不要输出 sky/path/ground/wall/light/shadow/text/rune inscription 等环境或纹理标签。"
        f"最多输出 {max_objects} 个类别。"
        "禁止词汇：box, object, thing, item, container, shape。"
        "输出格式："
        "{\"objects\": [{\"name\": \"computer\", \"num\": 1, "
        "\"visual_description\": \"...\", \"reason\": \"...\", "
        "\"is_occluded\": false, \"occluded_by\": []}]}"
    )


def _clean_label(raw: Any) -> str:
    name = _simple_normalize(str(raw or ""))
    if not name or name in _RESERVED_LABELS:
        return ""
    return name


def _extract_labels_from_payload_single_image(payload: Any, max_objects: int) -> List[str]:
    items: List[Any] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("objects"), list):
            items = payload.get("objects", [])
        elif isinstance(payload.get("labels"), list):
            items = payload.get("labels", [])
    elif isinstance(payload, list):
        items = payload

    labels: List[str] = []
    seen = set()
    for item in items:
        if isinstance(item, dict):
            raw = item.get("name") or item.get("label")
        else:
            raw = item
        name = _clean_label(raw)
        if not name or name in seen:
            continue
        seen.add(name)
        labels.append(name)
        if len(labels) >= max_objects:
            break
    return labels


def _extract_labels_from_text_fallback_single_image(raw: str, max_objects: int) -> List[str]:
    labels: List[str] = []
    seen = set()

    for match in re.finditer(r'"name"\s*:\s*"([^"]+)"', raw, flags=re.IGNORECASE):
        name = _clean_label(match.group(1))
        if not name or name in seen:
            continue
        seen.add(name)
        labels.append(name)
        if len(labels) >= max_objects:
            return labels

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        match = re.match(r"(?i)^(?:name|label)\s*[:：]\s*(.+)$", line)
        if not match:
            continue
        name = _clean_label(match.group(1).strip().strip('",'))
        if not name or name in seen:
            continue
        seen.add(name)
        labels.append(name)
        if len(labels) >= max_objects:
            break
    return labels


def _write_labels_json(
    path: Path,
    image_path: Path,
    scene_name: str,
    width: int,
    height: int,
    labels: List[str],
) -> None:
    payload = {
        "video": str(image_path),
        "video_name": scene_name,
        "image": str(image_path),
        "image_name": image_path.name,
        "num_frames": 1,
        "fps": 1.0,
        "width": int(width),
        "height": int(height),
        "keyframes": [0],
        "labels": labels,
        "labels_per_keyframe": {"0": list(labels)},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_labels_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_labels_from_json(path: Path) -> Tuple[List[str], Dict[int, List[str]]]:
    payload = _load_labels_json(path)
    raw_labels = payload.get("labels", [])
    labels: List[str] = []
    seen = set()
    for item in raw_labels:
        name = _simple_normalize(str(item or ""))
        if not name or name in seen:
            continue
        seen.add(name)
        labels.append(name)
    labels_per_keyframe_raw = payload.get("labels_per_keyframe", {})
    labels_per_keyframe: Dict[int, List[str]] = {}
    if isinstance(labels_per_keyframe_raw, dict):
        for key, value in labels_per_keyframe_raw.items():
            try:
                frame_id = int(key)
            except Exception:
                continue
            if not isinstance(value, list):
                continue
            frame_labels: List[str] = []
            local_seen = set()
            for item in value:
                name = _simple_normalize(str(item or ""))
                if not name or name in local_seen:
                    continue
                local_seen.add(name)
                frame_labels.append(name)
            labels_per_keyframe[frame_id] = frame_labels
    if not labels_per_keyframe:
        labels_per_keyframe = {0: list(labels)}
    return labels, labels_per_keyframe


def _run_qwen_labels_api(
    image_path: Path,
    qwen_api_model: str,
    qwen_api_model_list: str,
    qwen_api_base_url: str,
    qwen_api_key_env: str,
    max_new_tokens: int,
    max_objects: int,
    aggregate_threshold: int,
    keep_set: Optional[set[str]],
    drop_set: Optional[set[str]],
) -> Tuple[List[str], str, Optional[Any]]:
    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "OpenAI SDK not available. Please install `openai` in the current environment."
        ) from exc

    api_key = os.getenv(qwen_api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing API key. Set environment variable: {qwen_api_key_env}")

    client = OpenAI(api_key=api_key, base_url=qwen_api_base_url)
    print(
        f"[INFO] Qwen API fallback candidates: "
        f"{_build_qwen_api_model_candidates(qwen_api_model, qwen_api_model_list)}"
    )
    prompt = _build_qwen_single_image_prompt(
        max_objects=max_objects,
        aggregate_threshold=aggregate_threshold,
    )
    raw, used_model, _attempted_models = _run_qwen_api_chat_with_fallback(
        client=client,
        model=qwen_api_model,
        fallback_models=qwen_api_model_list,
        image_paths=[image_path],
        prompt=prompt,
        max_new_tokens=max_new_tokens,
    )
    if used_model != qwen_api_model:
        print(f"[INFO] Qwen single-image API resolved model: {used_model}")
    payload = _extract_json_payload(raw)
    labels = (
        _extract_labels_from_payload_single_image(payload, max_objects=max_objects)
        if payload is not None
        else []
    )
    if not labels:
        labels = _extract_labels_from_text_fallback_single_image(raw, max_objects=max_objects)
    merged_labels = _merge_labels([labels], keep_set, drop_set)
    return merged_labels, raw, payload


def _run_qwen_labels_local(
    image_path: Path,
    qwen_model_path: str,
    max_new_tokens: int,
    max_objects: int,
    aggregate_threshold: int,
    keep_set: Optional[set[str]],
    drop_set: Optional[set[str]],
) -> Tuple[List[str], str, Optional[Any]]:
    try:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Qwen dependencies not available. Please run label generation in the qwen env."
        ) from exc

    model = AutoModelForImageTextToText.from_pretrained(
        qwen_model_path,
        dtype="auto",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    processor = AutoProcessor.from_pretrained(qwen_model_path)

    image = Image.open(image_path).convert("RGB")
    prompt = _build_qwen_single_image_prompt(
        max_objects=max_objects,
        aggregate_threshold=aggregate_threshold,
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
    trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)]
    outputs = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    raw = outputs[0].strip() if outputs else ""
    payload = _extract_json_payload(raw)
    labels = (
        _extract_labels_from_payload_single_image(payload, max_objects=max_objects)
        if payload is not None
        else []
    )
    if not labels:
        labels = _extract_labels_from_text_fallback_single_image(raw, max_objects=max_objects)
    merged_labels = _merge_labels([labels], keep_set, drop_set)
    return merged_labels, raw, payload


def _run_qwen_labels(
    image_path: Path,
    qwen_backend: str,
    qwen_model: str,
    qwen_api_model: str,
    qwen_api_model_list: str,
    qwen_api_base_url: str,
    qwen_api_key_env: str,
    max_new_tokens: int,
    max_objects: int,
    aggregate_threshold: int,
    keep_set: Optional[set[str]],
    drop_set: Optional[set[str]],
) -> Tuple[List[str], str, Optional[Any]]:
    if qwen_backend == "api":
        return _run_qwen_labels_api(
            image_path=image_path,
            qwen_api_model=qwen_api_model,
            qwen_api_model_list=qwen_api_model_list,
            qwen_api_base_url=qwen_api_base_url,
            qwen_api_key_env=qwen_api_key_env,
            max_new_tokens=max_new_tokens,
            max_objects=max_objects,
            aggregate_threshold=aggregate_threshold,
            keep_set=keep_set,
            drop_set=drop_set,
        )
    if qwen_backend == "local":
        return _run_qwen_labels_local(
            image_path=image_path,
            qwen_model_path=qwen_model,
            max_new_tokens=max_new_tokens,
            max_objects=max_objects,
            aggregate_threshold=aggregate_threshold,
            keep_set=keep_set,
            drop_set=drop_set,
        )
    raise ValueError(f"Unsupported qwen backend: {qwen_backend}")


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = float(np.logical_and(mask_a, mask_b).sum())
    union = float(np.logical_or(mask_a, mask_b).sum())
    if union <= 0.0:
        return 0.0
    return inter / union


def _mask_cover(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = float(np.logical_and(mask_a, mask_b).sum())
    denom = float(min(mask_a.sum(), mask_b.sum()))
    if denom <= 0.0:
        return 0.0
    return inter / denom


def _is_duplicate_mask(mask: np.ndarray, existing_masks: Sequence[np.ndarray]) -> bool:
    for existing in existing_masks:
        if _mask_iou(mask, existing) >= 0.85:
            return True
        if _mask_cover(mask, existing) >= 0.92:
            return True
    return False


def _save_mask(mask: np.ndarray, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = np.zeros(mask.shape, dtype=np.uint8)
    out[mask > 0] = 255
    Image.fromarray(out).save(path)
    return int((out > 0).sum())


def _collect_sam3_candidates(
    image_path: Path,
    labels: List[str],
    ckpt_path: Optional[str],
    confidence_threshold: float,
) -> Tuple[Dict[str, List[Dict[str, Any]]], int, int]:
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor  # type: ignore
    from sam3.model_builder import build_sam3_image_model  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam3_image_model(
        checkpoint_path=ckpt_path,
        load_from_HF=ckpt_path is None,
        device=device,
        enable_inst_interactivity=False,
    )
    processor = Sam3Processor(
        model=model,
        device=device,
        confidence_threshold=float(confidence_threshold),
    )

    image = Image.open(image_path)
    if image.mode == "RGBA":
        bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(bg, image)
    image = image.convert("RGB")
    width, height = image.size
    state = processor.set_image(image)

    label_to_candidates: Dict[str, List[Dict[str, Any]]] = {}
    for label in labels:
        processor.reset_all_prompts(state)
        state = processor.set_text_prompt(prompt=label, state=state)
        raw_masks = state.get("masks")
        raw_scores = state.get("scores")
        candidates: List[Dict[str, Any]] = []
        if raw_masks is not None and raw_scores is not None and len(raw_scores) > 0:
            for idx in range(raw_masks.shape[0]):
                mask = raw_masks[idx, 0].detach().cpu().numpy().astype(bool)
                if not mask.any():
                    continue
                candidates.append(
                    {
                        "mask": mask,
                        "score": float(raw_scores[idx].detach().cpu().item()),
                        "proposal_index": int(idx),
                    }
                )
        label_to_candidates[label] = candidates
    return label_to_candidates, int(width), int(height)


def _load_image_for_sam2(image_path: Path, mode: str = "crop"):
    import cv2
    import torch
    from torchvision import transforms as TF

    if mode not in ("crop", "pad"):
        raise ValueError("mode must be crop or pad")
    img = Image.open(image_path)
    if img.mode == "RGBA":
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")

    target_size = 518
    to_tensor = TF.ToTensor()
    width, height = img.size
    if mode == "pad":
        if width >= height:
            new_width = target_size
            new_height = round(height * (new_width / width) / 14) * 14
        else:
            new_height = target_size
            new_width = round(width * (new_height / height) / 14) * 14
    else:
        new_width = target_size
        new_height = round(height * (new_width / width) / 14) * 14

    img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
    img_tensor = to_tensor(img)
    if mode == "crop" and new_height > target_size:
        start_y = (new_height - target_size) // 2
        img_tensor = img_tensor[:, start_y : start_y + target_size, :]
    if mode == "pad":
        h_padding = target_size - img_tensor.shape[1]
        w_padding = target_size - img_tensor.shape[2]
        if h_padding > 0 or w_padding > 0:
            pad_top = h_padding // 2
            pad_bottom = h_padding - pad_top
            pad_left = w_padding // 2
            pad_right = w_padding - pad_left
            img_tensor = torch.nn.functional.pad(
                img_tensor,
                (pad_left, pad_right, pad_top, pad_bottom),
                mode="constant",
                value=1.0,
            )

    image_tensor = img_tensor
    image_np = (image_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    h, w = image_tensor.shape[1], image_tensor.shape[2]
    return image_tensor, image_bgr, h, w


def _collect_sam2_candidates(
    image_path: Path,
    labels: List[str],
    sam2_ckpt: Path,
    sam2_config: Path,
    gdino_config: Path,
    gdino_ckpt: Path,
    box_threshold: float,
    text_threshold: float,
) -> Tuple[Dict[str, List[Dict[str, Any]]], int, int]:
    import torch
    from torchvision.ops import box_convert

    from grounding_dino.groundingdino.util.inference import load_model, predict
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gdino = load_model(
        model_config_path=str(gdino_config),
        model_checkpoint_path=str(gdino_ckpt),
        device=device,
    ).to(device)
    sam2_model = build_sam2(str(sam2_config), str(sam2_ckpt), device=device).to(device)
    sam2_predictor = SAM2ImagePredictor(sam2_model)

    image_tensor, image_bgr, h, w = _load_image_for_sam2(image_path)
    sam2_predictor.set_image(image_bgr)

    label_to_candidates: Dict[str, List[Dict[str, Any]]] = {}
    for label in labels:
        caption = label.lower().strip()
        if not caption.endswith("."):
            caption += "."
        boxes, confidences, _labels = predict(
            model=gdino,
            image=image_tensor,
            caption=caption,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=device,
        )
        candidates: List[Dict[str, Any]] = []
        if boxes is not None and len(boxes) > 0:
            order = torch.argsort(confidences, descending=True).tolist()
            for idx in order:
                box = boxes[idx].to(device)
                box = box * torch.tensor([w, h, w, h], device=box.device)
                box_xyxy = box_convert(
                    boxes=box.unsqueeze(0),
                    in_fmt="cxcywh",
                    out_fmt="xyxy",
                ).cpu().numpy()
                masks, _scores, _ = sam2_predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=box_xyxy,
                    multimask_output=False,
                )
                if masks is None or len(masks) == 0:
                    continue
                mask = masks[0].astype(bool)
                if not mask.any():
                    continue
                candidates.append(
                    {
                        "mask": mask,
                        "score": float(confidences[idx].detach().cpu().item()),
                        "proposal_index": int(idx),
                    }
                )
        label_to_candidates[label] = candidates
    return label_to_candidates, int(w), int(h)


def _select_instances_for_label(
    candidates: Sequence[Dict[str, Any]],
    min_obj_area: int,
    max_instances_per_label: int,
) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    kept_masks: List[np.ndarray] = []
    ordered = sorted(candidates, key=lambda item: float(item.get("score", 0.0)), reverse=True)
    for candidate in ordered:
        mask = np.asarray(candidate.get("mask")).astype(bool)
        area = int(mask.sum())
        if area < int(min_obj_area):
            continue
        if _is_duplicate_mask(mask, kept_masks):
            continue
        item = dict(candidate)
        item["mask"] = mask
        item["area"] = area
        kept.append(item)
        kept_masks.append(mask)
        if len(kept) >= int(max_instances_per_label):
            break
    return kept


def _write_scene_json(
    scene_dir: Path,
    image_path: Path,
    scene_objects: List[Dict[str, Any]],
) -> Path:
    scene_json_path = scene_dir / "scene.json"
    payload = {
        "image": image_path.name,
        "objects": scene_objects,
    }
    scene_json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return scene_json_path


def _write_mask_outputs(
    scene_dir: Path,
    image_path: Path,
    scene_name: str,
    labels: List[str],
    labels_per_keyframe: Dict[int, List[str]],
    label_to_candidates: Dict[str, List[Dict[str, Any]]],
    width: int,
    height: int,
    output_root: Path,
    batch_config: Optional[Path],
    default_category: str,
    min_obj_area: int,
    max_instances_per_label: int,
    backend: str,
    labels_json_path: Optional[Path],
) -> Tuple[Path, Path, Path]:
    mask_root = scene_dir / "masks"
    scene_objects: List[Dict[str, Any]] = []
    summary_objects: List[Dict[str, Any]] = []
    dropped_objects: List[Dict[str, Any]] = []

    for label in labels:
        kept_instances = _select_instances_for_label(
            candidates=label_to_candidates.get(label, []),
            min_obj_area=min_obj_area,
            max_instances_per_label=max_instances_per_label,
        )
        if not kept_instances:
            dropped_objects.append({"label": label, "reason": "no_valid_mask"})
            continue
        label_id = _safe_id(label)
        for inst_idx, inst in enumerate(kept_instances, start=1):
            obj_name = f"{label_id}_{inst_idx:02d}"
            mask_rel = Path("masks") / obj_name / "frame_000000.png"
            mask_path = (scene_dir / mask_rel).resolve()
            area = _save_mask(np.asarray(inst["mask"]).astype(bool), mask_path)
            scene_objects.append(
                {
                    "id": obj_name,
                    "name": obj_name,
                    "label": label,
                    "prompt": label,
                    "mask": str(mask_rel.as_posix()),
                    "is_occluded": False,
                    "category": default_category,
                }
            )
            summary_objects.append(
                {
                    "name": obj_name,
                    "label": label,
                    "frames_with_mask": 1,
                    "max_area": int(area),
                    "median_area": float(area),
                    "valid_frames": 1,
                    "occluded_frames": 0,
                    "median_iou": 1.0,
                    "median_motion_px": 0.0,
                    "is_static": default_category == "static",
                    "category": default_category,
                    "category_source": "single_image_default",
                    "backend": backend,
                    "score": float(inst.get("score", 0.0)),
                    "proposal_index": int(inst.get("proposal_index", -1)),
                    "masks_dir": str(mask_path.parent.resolve()),
                    "mask": str(mask_rel.as_posix()),
                }
            )

    if not summary_objects:
        raise RuntimeError("Mask generation produced 0 valid objects")

    scene_json_path = _write_scene_json(scene_dir=scene_dir, image_path=image_path, scene_objects=scene_objects)

    meta_dir = output_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    summary_path = _summary_json_path(output_root, scene_name)
    summary = {
        "scene_dir": str(scene_dir),
        "scene_name": scene_name,
        "video": str(image_path),
        "video_name": scene_name,
        "image": str(image_path),
        "image_name": image_path.name,
        "num_frames": 1,
        "fps": 1.0,
        "width": int(width),
        "height": int(height),
        "keyframes": [0],
        "labels": list(labels),
        "labels_per_keyframe": {str(k): v for k, v in labels_per_keyframe.items()},
        "objects": summary_objects,
        "dropped_objects": dropped_objects,
        "mask_root": str(mask_root.resolve()),
        "labels_json": str(labels_json_path.resolve()) if labels_json_path is not None else None,
        "backend": backend,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    cfg_path = _pipeline_config_path(output_root, scene_name)
    if batch_config is not None:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        pipeline_cfg = {
            "batch_config": str(batch_config.resolve()),
            "scene_dir": str(scene_dir),
            "scene_name": scene_name,
            "image_path": str(image_path),
            "output_root": str(output_root.resolve()),
            "mask_glob": "frame_*.png",
            "tracker_mask_mode": "static",
            "objects": [
                {
                    "name": obj["name"],
                    "masks_dir": obj["masks_dir"],
                    "category": obj["category"],
                    "is_occluded": False,
                }
                for obj in summary_objects
            ],
        }
        cfg_path.write_text(json.dumps(pipeline_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return scene_json_path, summary_path, cfg_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-image Qwen labels + SAM masks pipeline")
    parser.add_argument("--scene-dir", type=Path, required=True, help="Scene directory with a single input image")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=("all", "labels", "masks"),
        help="Run labels only, masks only, or both",
    )
    parser.add_argument("--scene-name", type=str, default="", help="Optional scene name override")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"), help="Output root")
    parser.add_argument("--labels-json", type=Path, default=None, help="Existing labels json for masks mode")
    parser.add_argument("--labels", type=str, default="", help="Comma-separated labels to bypass Qwen")

    parser.add_argument(
        "--qwen-backend",
        type=str,
        default="api",
        choices=("api", "local"),
        help="Qwen label backend",
    )
    parser.add_argument(
        "--qwen-model",
        type=str,
        default="Qwen/Qwen3-VL-8B-Instruct",
        help="Local Qwen model path or HF id",
    )
    parser.add_argument(
        "--qwen-api-model",
        type=str,
        default=DEFAULT_QWEN_API_MODEL,
        help="Qwen API model name",
    )
    parser.add_argument(
        "--qwen-api-model-list",
        type=str,
        default=DEFAULT_QWEN_API_MODEL_LIST,
        help="Comma/space-separated fallback Qwen API models used when the primary model is unavailable or out of quota",
    )
    parser.add_argument(
        "--qwen-api-base-url",
        type=str,
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        help="DashScope OpenAI-compatible base URL",
    )
    parser.add_argument(
        "--qwen-api-key-env",
        type=str,
        default="DASHSCOPE_API_KEY",
        help="Environment variable name for API key",
    )
    parser.add_argument("--max-objects", type=int, default=15, help="Max labels")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="Qwen max new tokens")
    parser.add_argument(
        "--aggregate-threshold",
        type=int,
        default=10,
        help="Aggregate threshold for label counts",
    )
    parser.add_argument("--keep-labels", type=str, default="", help="Comma-separated keep list")
    parser.add_argument("--drop-labels", type=str, default="", help="Comma-separated drop list")

    parser.add_argument(
        "--backend",
        choices=("sam3",),
        default="sam3",
        help="Mask backend (single-image path supports sam3 only)",
    )
    parser.add_argument(
        "--default-category",
        type=str,
        choices=("static", "rigid"),
        default="static",
        help="Category assigned to all single-image instances",
    )
    parser.add_argument("--min-obj-area", type=int, default=200, help="Minimum accepted mask area")
    parser.add_argument(
        "--max-instances-per-label",
        type=int,
        default=20,
        help="Maximum kept instances per label",
    )
    parser.add_argument(
        "--batch-config",
        type=Path,
        default=None,
        help="Batch config path for pipeline_config.json",
    )
    parser.add_argument(
        "--sam3-ckpt",
        type=Path,
        default=_REPO_ROOT / "sam3" / "checkpoints" / "sam3" / "sam3.pt",
    )
    parser.add_argument("--sam3-confidence-threshold", type=float, default=0.35)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_dir = args.scene_dir.expanduser().resolve()
    if not scene_dir.is_dir():
        raise FileNotFoundError(scene_dir)

    scene_name = str(args.scene_name or scene_dir.name).strip() or scene_dir.name
    output_root = args.output_root.expanduser().resolve()
    image_path = _find_single_image(scene_dir)
    width, height = _image_info(image_path)
    keep_set = _parse_csv_set(args.keep_labels)
    drop_set = _parse_csv_set(args.drop_labels)
    labels_json_path = _labels_json_path(output_root, scene_name, args.labels_json)

    labels: List[str] = []
    labels_per_keyframe: Dict[int, List[str]] = {0: []}

    if args.qwen_backend == "api":
        print(f"[INFO] Qwen API model: {args.qwen_api_model}")
        print(
            "[INFO] Qwen API model candidates: "
            f"{_build_qwen_api_model_candidates(args.qwen_api_model, args.qwen_api_model_list)}"
        )

    if args.mode in ("labels", "all"):
        if args.labels:
            raw_labels = [_simple_normalize(x) for x in args.labels.split(",")]
            labels = _merge_labels([[x for x in raw_labels if x]], keep_set or None, drop_set or None)
        else:
            labels, _raw, _payload = _run_qwen_labels(
                image_path=image_path,
                qwen_backend=args.qwen_backend,
                qwen_model=args.qwen_model,
                qwen_api_model=args.qwen_api_model,
                qwen_api_model_list=args.qwen_api_model_list,
                qwen_api_base_url=args.qwen_api_base_url,
                qwen_api_key_env=args.qwen_api_key_env,
                max_new_tokens=int(args.max_new_tokens),
                max_objects=int(args.max_objects),
                aggregate_threshold=int(args.aggregate_threshold),
                keep_set=keep_set or None,
                drop_set=drop_set or None,
            )
        if not labels:
            raise RuntimeError("Qwen returned 0 labels for the single image.")
        labels_per_keyframe = {0: list(labels)}
        _write_labels_json(
            path=labels_json_path,
            image_path=image_path,
            scene_name=scene_name,
            width=width,
            height=height,
            labels=labels,
        )
        print(f"[OK] Labels: {labels_json_path}")
        if args.mode == "labels":
            return

    if args.mode == "masks":
        if args.labels:
            raw_labels = [_simple_normalize(x) for x in args.labels.split(",")]
            labels = _merge_labels([[x for x in raw_labels if x]], keep_set or None, drop_set or None)
            labels_per_keyframe = {0: list(labels)}
        else:
            if not labels_json_path.is_file():
                raise FileNotFoundError(
                    f"Labels not found. Run mode=labels first or pass --labels-json: {labels_json_path}"
                )
            labels, labels_per_keyframe = _extract_labels_from_json(labels_json_path)
        if not labels:
            raise RuntimeError("No labels available for mask generation.")

    batch_config = args.batch_config.expanduser().resolve() if args.batch_config is not None else None
    ckpt = _resolve_path_arg(args.sam3_ckpt, _REPO_ROOT)
    if not ckpt.exists():
        raise FileNotFoundError(f"SAM3 checkpoint not found: {ckpt}")
    label_to_candidates, mask_width, mask_height = _collect_sam3_candidates(
        image_path=image_path,
        labels=labels,
        ckpt_path=str(ckpt),
        confidence_threshold=float(args.sam3_confidence_threshold),
    )

    scene_json_path, summary_path, cfg_path = _write_mask_outputs(
        scene_dir=scene_dir,
        image_path=image_path,
        scene_name=scene_name,
        labels=labels,
        labels_per_keyframe=labels_per_keyframe,
        label_to_candidates=label_to_candidates,
        width=mask_width,
        height=mask_height,
        output_root=output_root,
        batch_config=batch_config,
        default_category=args.default_category,
        min_obj_area=int(args.min_obj_area),
        max_instances_per_label=int(args.max_instances_per_label),
        backend=args.backend,
        labels_json_path=labels_json_path if labels_json_path.exists() else None,
    )
    print(f"[OK] scene.json: {scene_json_path}")
    print(f"[OK] Summary: {summary_path}")
    if batch_config is not None:
        print(f"[OK] Recon config: {cfg_path}")


if __name__ == "__main__":
    main()
