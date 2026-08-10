#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from json import JSONDecodeError
from pathlib import Path
from typing import Any, Dict, List, Sequence


def _parse_label_csv(raw: str) -> List[str]:
    labels: List[str] = []
    seen = set()
    for part in str(raw or "").split(","):
        label = _normalize_label(part)
        if not label or label in seen:
            continue
        seen.add(label)
        labels.append(label)
    return labels


def _normalize_label(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    text = text.replace("-", " ").replace("_", " ")
    text = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in text)
    return " ".join(text.split()).strip()


def _ordered_union(*sequences: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for seq in sequences:
        for item in seq:
            label = _normalize_label(item)
            if not label or label in seen:
                continue
            seen.add(label)
            out.append(label)
    return out


def _strip_trailing_commas(text: str) -> str:
    out: List[str] = []
    in_string = False
    escaped = False
    idx = 0
    while idx < len(text):
        ch = text[idx]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            idx += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            idx += 1
            continue
        if ch == ",":
            look_ahead = idx + 1
            while look_ahead < len(text) and text[look_ahead] in " \t\r\n":
                look_ahead += 1
            if look_ahead < len(text) and text[look_ahead] in "]}":
                idx += 1
                continue
        out.append(ch)
        idx += 1
    return "".join(out)


def _load_json(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except JSONDecodeError:
        repaired = _strip_trailing_commas(text)
        if repaired == text:
            raise
        payload = json.loads(repaired)
        print(f"[warn] repaired malformed JSON while reading: {path}")
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _backup_file(path: Path) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = path.with_name(f"{path.name}.bak.{ts}")
    shutil.copy2(path, backup_path)
    return backup_path


def _ensure_mapping(payload: Dict[str, Any], key: str) -> Dict[str, Any]:
    value = payload.get(key)
    if isinstance(value, dict):
        return value
    value = {}
    payload[key] = value
    return value


def _update_labels_payload(
    payload: Dict[str, Any],
    add_labels: Sequence[str],
    default_category: str,
    overwrite_category: bool,
) -> Dict[str, Any]:
    labels = payload.get("labels")
    payload["labels"] = _ordered_union(labels if isinstance(labels, list) else [], add_labels)

    keyframes = payload.get("keyframes")
    if not isinstance(keyframes, list):
        keyframes = []
    labels_per_keyframe = payload.get("labels_per_keyframe")
    updated_lpk: Dict[str, List[str]] = {}
    if isinstance(labels_per_keyframe, dict):
        for raw_key, value in labels_per_keyframe.items():
            updated_lpk[str(raw_key)] = _ordered_union(value if isinstance(value, list) else [], add_labels)
    for frame_id in keyframes:
        key = str(int(frame_id))
        updated_lpk.setdefault(key, list(payload["labels"]))
    payload["labels_per_keyframe"] = updated_lpk

    categories = _ensure_mapping(payload, "label_categories")
    reasons = _ensure_mapping(payload, "label_category_reasons")
    visuals = _ensure_mapping(payload, "label_visual_descriptions")
    for label in add_labels:
        if overwrite_category or label not in categories:
            categories[label] = default_category
        if overwrite_category or label not in reasons:
            reasons[label] = "manual_label_add"
        visuals.setdefault(label, "")
    return payload


def _update_meta_payload(
    payload: Dict[str, Any],
    add_labels: Sequence[str],
    default_category: str,
    overwrite_category: bool,
) -> Dict[str, Any]:
    labels = payload.get("labels")
    payload["labels"] = _ordered_union(labels if isinstance(labels, list) else [], add_labels)

    categories = _ensure_mapping(payload, "label_categories")
    reasons = _ensure_mapping(payload, "label_category_reasons")
    visuals = _ensure_mapping(payload, "label_visual_descriptions")
    parsed_payload = payload.get("parsed_payload")
    if not isinstance(parsed_payload, dict):
        parsed_payload = {}
        payload["parsed_payload"] = parsed_payload
    objects = parsed_payload.get("objects")
    if not isinstance(objects, list):
        objects = []
        parsed_payload["objects"] = objects

    existing_names = {_normalize_label(item.get("name")) for item in objects if isinstance(item, dict)}
    for label in add_labels:
        if overwrite_category or label not in categories:
            categories[label] = default_category
        if overwrite_category or label not in reasons:
            reasons[label] = "manual_label_add"
        visuals.setdefault(label, "")
        if overwrite_category:
            for item in objects:
                if not isinstance(item, dict):
                    continue
                if _normalize_label(item.get("name")) != label:
                    continue
                item["category"] = default_category
                item["reason"] = "manual_label_add"
        if label not in existing_names:
            objects.append(
                {
                    "name": label,
                    "num": 1,
                    "visual_description": "",
                    "category": default_category,
                    "reason": "manual_label_add",
                    "is_occluded": False,
                    "occluded_by": [],
                }
            )
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Append labels into a video labels JSON before SAM3 masks run.")
    parser.add_argument("--labels-json", type=Path, required=True, help="Path to *_labels.json")
    parser.add_argument("--add-labels", type=str, required=True, help="Comma-separated labels to append")
    parser.add_argument(
        "--default-category",
        type=str,
        default="static",
        choices=["static", "rigid", "deform"],
        help="Category assigned to newly added labels",
    )
    parser.add_argument(
        "--overwrite-category",
        action="store_true",
        help="Also overwrite category for labels that already exist",
    )
    parser.add_argument("--print-json", action="store_true", help="Print updated JSON after overwriting it")
    args = parser.parse_args(argv)

    labels_json = args.labels_json.expanduser().resolve()
    if not labels_json.is_file():
        raise FileNotFoundError(f"labels json not found: {labels_json}")

    add_labels = _parse_label_csv(args.add_labels)
    if not add_labels:
        raise RuntimeError("No valid labels were provided in --add-labels.")

    payload = _load_json(labels_json)
    before_labels = payload.get("labels", [])
    before_labels = before_labels if isinstance(before_labels, list) else []
    payload = _update_labels_payload(
        payload,
        add_labels,
        args.default_category,
        overwrite_category=bool(args.overwrite_category),
    )

    labels_backup = _backup_file(labels_json)
    _write_json(labels_json, payload)

    meta_backup = None
    meta_path_raw = str(payload.get("label_category_meta", "")).strip()
    if meta_path_raw:
        meta_path = Path(meta_path_raw).expanduser()
        if not meta_path.is_absolute():
            meta_path = (labels_json.parent / meta_path).resolve()
        else:
            meta_path = meta_path.resolve()
        if meta_path.is_file():
            meta_payload = _load_json(meta_path)
            meta_payload = _update_meta_payload(
                meta_payload,
                add_labels,
                args.default_category,
                overwrite_category=bool(args.overwrite_category),
            )
            meta_backup = _backup_file(meta_path)
            _write_json(meta_path, meta_payload)

    after_labels = payload.get("labels", [])
    added_now = [label for label in add_labels if label in after_labels and label not in before_labels]
    already_present = [label for label in add_labels if label in before_labels]

    print(f"[ok] labels json updated: {labels_json}")
    print(f"[ok] backup: {labels_backup}")
    print(f"[ok] labels before: {before_labels}")
    print(f"[ok] labels after: {after_labels}")
    print(f"[ok] added labels: {added_now}")
    if already_present:
        print(f"[warn] labels already present: {already_present}")
    if meta_backup is not None:
        print(f"[ok] synced label_category_meta backup: {meta_backup}")

    if args.print_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
