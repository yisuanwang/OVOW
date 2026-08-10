#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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


def _resolve_path_arg(raw: Path | str, base: Path) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = (base / path).resolve()
    return path


def _safe_id(name: str) -> str:
    out = []
    for c in str(name or "").lower():
        if c.isalnum():
            out.append(c)
        elif c in {" ", "-", "_"}:
            out.append("_")
    cleaned = "".join(out).strip("_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned or "obj"


def _normalize_category(raw: Any, default_category: str) -> str:
    text = str(raw or "").strip().lower()
    if text in {"static", "rigid"}:
        return text
    return default_category


def _find_single_image(scene_dir: Path, scene_json: Dict[str, Any]) -> Path:
    image_name = str(scene_json.get("image") or "").strip()
    if image_name:
        image_path = (scene_dir / image_name).resolve()
        if image_path.is_file():
            return image_path
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    cands = [p for p in scene_dir.iterdir() if p.is_file() and p.suffix in exts]
    if len(cands) != 1:
        raise RuntimeError(f"Expected exactly one scene image in {scene_dir}, found {len(cands)}")
    return cands[0].resolve()


def _normalize_objects(scene_json: Dict[str, Any], default_category: str) -> List[Dict[str, Any]]:
    raw_objects = scene_json.get("objects", [])
    if not isinstance(raw_objects, list):
        raise ValueError("scene.json objects must be a list")

    objects: List[Dict[str, Any]] = []
    seen_ids: Dict[str, int] = {}
    for idx, entry in enumerate(raw_objects):
        if not isinstance(entry, dict):
            continue
        prompt = str(entry.get("prompt") or entry.get("name") or entry.get("id") or "").strip()
        if not prompt:
            continue
        base_id = _safe_id(entry.get("id") or entry.get("name") or f"obj_{idx + 1}")
        count = seen_ids.get(base_id, 0)
        seen_ids[base_id] = count + 1
        obj_id = base_id if count == 0 else f"{base_id}_{count + 1:02d}"
        objects.append(
            {
                "id": obj_id,
                "name": str(entry.get("name") or prompt).strip() or obj_id,
                "prompt": prompt,
                "is_occluded": bool(entry.get("is_occluded", False)),
                "seed": entry.get("seed"),
                "category": _normalize_category(entry.get("category"), default_category),
                "mask": f"masks/{obj_id}/frame_000000.png",
            }
        )
    return objects


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = float(np.logical_and(mask_a, mask_b).sum())
    union = float(np.logical_or(mask_a, mask_b).sum())
    if union <= 0:
        return 0.0
    return inter / union


def _select_mask(
    masks: Sequence[np.ndarray],
    scores: Sequence[float],
    used_masks: Sequence[np.ndarray],
    min_obj_area: int,
) -> Optional[np.ndarray]:
    if not masks:
        return None
    order = sorted(range(len(masks)), key=lambda i: float(scores[i]), reverse=True)
    fallback: Optional[np.ndarray] = None
    for idx in order:
        mask = np.asarray(masks[idx]).astype(bool)
        area = int(mask.sum())
        if area < int(min_obj_area):
            continue
        if fallback is None:
            fallback = mask
        if any(_mask_iou(mask, used) >= 0.98 for used in used_masks):
            continue
        return mask
    return fallback


def _save_mask(mask: np.ndarray, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask_u8 = np.zeros(mask.shape, dtype=np.uint8)
    mask_u8[mask > 0] = 255
    Image.fromarray(mask_u8).save(path)
    return int((mask_u8 > 0).sum())


def _run_sam3_backend(
    image_path: Path,
    objects: List[Dict[str, Any]],
    ckpt_path: Optional[str],
    confidence_threshold: float,
    min_obj_area: int,
) -> Tuple[List[Dict[str, Any]], int, int]:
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
    processor = Sam3Processor(model=model, device=device, confidence_threshold=float(confidence_threshold))

    image = Image.open(image_path)
    if image.mode == "RGBA":
        bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(bg, image)
    image = image.convert("RGB")
    width, height = image.size
    state = processor.set_image(image)

    used_masks: List[np.ndarray] = []
    kept: List[Dict[str, Any]] = []
    for obj in objects:
        processor.reset_all_prompts(state)
        state = processor.set_text_prompt(prompt=obj["prompt"], state=state)
        raw_masks = state.get("masks")
        raw_scores = state.get("scores")
        if raw_masks is None or raw_scores is None or len(raw_scores) == 0:
            obj["_missing_reason"] = "no_sam3_prediction"
            continue

        masks = [raw_masks[i, 0].detach().cpu().numpy().astype(bool) for i in range(raw_masks.shape[0])]
        scores = [float(raw_scores[i].detach().cpu().item()) for i in range(raw_scores.shape[0])]
        chosen = _select_mask(masks, scores, used_masks, min_obj_area=min_obj_area)
        if chosen is None:
            obj["_missing_reason"] = "no_valid_mask"
            continue
        used_masks.append(chosen)
        obj["_mask_array"] = chosen
        obj["score"] = max(scores) if scores else 0.0
        obj["backend"] = "sam3"
        kept.append(obj)
    return kept, width, height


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


def _run_sam2_backend(
    image_path: Path,
    objects: List[Dict[str, Any]],
    sam2_ckpt: Path,
    sam2_config: Path,
    gdino_config: Path,
    gdino_ckpt: Path,
    box_threshold: float,
    text_threshold: float,
    min_obj_area: int,
) -> Tuple[List[Dict[str, Any]], int, int]:
    import cv2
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

    used_masks: List[np.ndarray] = []
    kept: List[Dict[str, Any]] = []
    for obj in objects:
        caption = obj["prompt"].lower().strip()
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
        if boxes is None or len(boxes) == 0:
            obj["_missing_reason"] = "no_gdino_box"
            continue
        order = torch.argsort(confidences, descending=True).tolist()
        cand_masks: List[np.ndarray] = []
        cand_scores: List[float] = []
        for idx in order:
            box = boxes[idx].to(device)
            box = box * torch.tensor([w, h, w, h], device=box.device)
            box_xyxy = box_convert(boxes=box.unsqueeze(0), in_fmt="cxcywh", out_fmt="xyxy").cpu().numpy()
            masks, scores, _ = sam2_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box_xyxy,
                multimask_output=False,
            )
            if masks is None or len(masks) == 0:
                continue
            cand_masks.append(masks[0].astype(bool))
            cand_scores.append(float(confidences[idx].detach().cpu().item()))
        chosen = _select_mask(cand_masks, cand_scores, used_masks, min_obj_area=min_obj_area)
        if chosen is None:
            obj["_missing_reason"] = "no_valid_mask"
            continue
        used_masks.append(chosen)
        obj["_mask_array"] = chosen
        obj["score"] = max(cand_scores) if cand_scores else 0.0
        obj["backend"] = "sam2"
        kept.append(obj)
    return kept, int(w), int(h)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build single-image masks from scene.json via SAM3 or SAM2.")
    parser.add_argument("--scene-dir", type=Path, required=True, help="Scene directory with scene.json and one image")
    parser.add_argument("--backend", choices=("sam3", "sam2"), default="sam3", help="Mask backend")
    parser.add_argument("--output-root", type=Path, default=None, help="Optional output root for summary + recon config")
    parser.add_argument("--scene-name", type=str, default="", help="Optional scene name override")
    parser.add_argument("--batch-config", type=Path, default=None, help="Batch config path for pipeline_config.json")
    parser.add_argument("--default-category", type=str, choices=("static", "rigid"), default="static")
    parser.add_argument("--missing-policy", choices=("drop", "error"), default="drop")
    parser.add_argument("--min-obj-area", type=int, default=64, help="Minimum accepted mask area")

    parser.add_argument(
        "--sam3-ckpt",
        type=Path,
        default=_REPO_ROOT / "sam3" / "checkpoints" / "sam3" / "sam3.pt",
    )
    parser.add_argument("--sam3-confidence-threshold", type=float, default=0.35)

    parser.add_argument(
        "--sam2-ckpt",
        type=Path,
        default=_GSAM_ROOT / "checkpoints" / "sam2_hiera_large.pt",
    )
    parser.add_argument(
        "--sam2-config",
        type=Path,
        default=_GSAM_ROOT / "sam2" / "configs" / "sam2.1" / "sam2.1_hiera_l.yaml",
    )
    parser.add_argument(
        "--gdino-config",
        type=Path,
        default=_GSAM_ROOT / "grounding_dino" / "groundingdino" / "config" / "GroundingDINO_SwinB_cfg.py",
    )
    parser.add_argument(
        "--gdino-ckpt",
        type=Path,
        default=_GSAM_ROOT / "gdino_checkpoints" / "groundingdino_swinb_cogcoor.pth",
    )
    parser.add_argument("--box-threshold", type=float, default=0.2)
    parser.add_argument("--text-threshold", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_dir = args.scene_dir.expanduser().resolve()
    scene_json_path = scene_dir / "scene.json"
    if not scene_json_path.is_file():
        raise FileNotFoundError(scene_json_path)

    scene_json = json.loads(scene_json_path.read_text(encoding="utf-8"))
    image_path = _find_single_image(scene_dir, scene_json)
    objects = _normalize_objects(scene_json, default_category=args.default_category)
    if not objects:
        raise RuntimeError(f"No objects found in {scene_json_path}")

    if args.backend == "sam3":
        ckpt = _resolve_path_arg(args.sam3_ckpt, _REPO_ROOT)
        if not ckpt.exists():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {ckpt}")
        kept, width, height = _run_sam3_backend(
            image_path=image_path,
            objects=objects,
            ckpt_path=str(ckpt),
            confidence_threshold=float(args.sam3_confidence_threshold),
            min_obj_area=int(args.min_obj_area),
        )
    else:
        sam2_ckpt = _resolve_path_arg(args.sam2_ckpt, _GSAM_ROOT)
        sam2_config = _resolve_path_arg(args.sam2_config, _GSAM_ROOT)
        gdino_config = _resolve_path_arg(args.gdino_config, _GSAM_ROOT)
        gdino_ckpt = _resolve_path_arg(args.gdino_ckpt, _GSAM_ROOT)
        for label, path in (
            ("sam2 checkpoint", sam2_ckpt),
            ("sam2 config", sam2_config),
            ("grounding dino config", gdino_config),
            ("grounding dino checkpoint", gdino_ckpt),
        ):
            if not path.exists():
                raise FileNotFoundError(f"{label} not found: {path}")
        kept, width, height = _run_sam2_backend(
            image_path=image_path,
            objects=objects,
            sam2_ckpt=sam2_ckpt,
            sam2_config=sam2_config,
            gdino_config=gdino_config,
            gdino_ckpt=gdino_ckpt,
            box_threshold=float(args.box_threshold),
            text_threshold=float(args.text_threshold),
            min_obj_area=int(args.min_obj_area),
        )

    dropped = [obj for obj in objects if obj not in kept]
    if dropped and args.missing_policy == "error":
        reasons = ", ".join(f"{obj['id']}:{obj.get('_missing_reason', 'missing')}" for obj in dropped)
        raise RuntimeError(f"Missing masks for some objects: {reasons}")
    if not kept:
        raise RuntimeError("Mask generation produced 0 valid objects")

    objects_out: List[Dict[str, Any]] = []
    summary_objects: List[Dict[str, Any]] = []
    for obj in kept:
        mask_rel = Path(str(obj["mask"]))
        mask_path = (scene_dir / mask_rel).resolve()
        area = _save_mask(np.asarray(obj.pop("_mask_array")), mask_path)
        objects_out.append(
            {
                "id": obj["id"],
                "name": obj["name"],
                "prompt": obj["prompt"],
                "mask": str(mask_rel.as_posix()),
                "is_occluded": bool(obj.get("is_occluded", False)),
                "seed": obj.get("seed"),
                "category": obj.get("category", args.default_category),
            }
        )
        summary_objects.append(
            {
                "name": obj["id"],
                "display_name": obj["name"],
                "prompt": obj["prompt"],
                "mask": str(mask_rel.as_posix()),
                "masks_dir": str(mask_path.parent),
                "frames_with_mask": 1,
                "max_area": int(area),
                "median_area": float(area),
                "is_static": obj.get("category", args.default_category) == "static",
                "category": obj.get("category", args.default_category),
                "backend": obj.get("backend", args.backend),
                "score": float(obj.get("score", 0.0)),
                "is_occluded": bool(obj.get("is_occluded", False)),
                "seed": obj.get("seed"),
            }
        )

    scene_json_out = {"image": image_path.name, "objects": objects_out}
    scene_json_path.write_text(json.dumps(scene_json_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Updated scene.json: {scene_json_path}")

    if args.output_root is not None:
        output_root = args.output_root.expanduser().resolve()
        scene_name = str(args.scene_name or scene_dir.name).strip() or scene_dir.name
        meta_dir = output_root / "metadata"
        meta_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "scene_dir": str(scene_dir),
            "scene_name": scene_name,
            "image": str(image_path),
            "image_name": image_path.name,
            "num_frames": 1,
            "fps": 1.0,
            "width": int(width),
            "height": int(height),
            "backend": args.backend,
            "objects": summary_objects,
            "dropped_objects": [
                {"id": obj["id"], "prompt": obj["prompt"], "reason": obj.get("_missing_reason", "missing")}
                for obj in dropped
            ],
        }
        summary_path = meta_dir / f"{scene_name}_mask_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] Summary: {summary_path}")

        if args.batch_config is not None:
            recon_root = output_root / "recon_ready" / scene_name
            recon_root.mkdir(parents=True, exist_ok=True)
            pipeline_cfg = {
                "batch_config": str(args.batch_config.expanduser().resolve()),
                "scene_dir": str(scene_dir),
                "scene_name": scene_name,
                "image_path": str(image_path),
                "output_root": str(output_root),
                "mask_glob": "frame_*.png",
                "tracker_mask_mode": "static",
                "objects": [
                    {
                        "name": obj["name"],
                        "masks_dir": obj["masks_dir"],
                        "category": obj["category"],
                        "is_occluded": obj["is_occluded"],
                        "seed": obj.get("seed"),
                    }
                    for obj in summary_objects
                ],
            }
            cfg_path = recon_root / "pipeline_config.json"
            cfg_path.write_text(json.dumps(pipeline_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[OK] Recon config: {cfg_path}")


if __name__ == "__main__":
    main()
