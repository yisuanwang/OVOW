#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from json import JSONDecodeError
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def _parse_label_csv(raw: str) -> List[str]:
    labels: List[str] = []
    seen = set()
    for part in str(raw or "").split(","):
        label = part.strip()
        if not label:
            continue
        norm = label.casefold()
        if norm in seen:
            continue
        seen.add(norm)
        labels.append(label)
    return labels


def _normalize_label(raw: Any) -> str:
    return str(raw or "").strip().casefold()


def _load_json(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except JSONDecodeError:
        repaired_text = _strip_trailing_commas(text)
        if repaired_text == text:
            raise
        data = json.loads(repaired_text)
        print(f"[warn] repaired malformed JSON while reading: {path}")
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected JSON object: {path}")
    return data


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _backup_file(path: Path) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = path.with_name(f"{path.name}.bak.{ts}")
    shutil.copy2(path, backup_path)
    return backup_path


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


def _filter_str_list(items: Any, drop_set: set[str]) -> List[str]:
    if not isinstance(items, list):
        return []
    out: List[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        if _normalize_label(item) in drop_set:
            continue
        out.append(item)
    return out


def _filter_mapping_keys(items: Any, drop_set: set[str]) -> Dict[str, Any]:
    if not isinstance(items, dict):
        return {}
    out: Dict[str, Any] = {}
    for key, value in items.items():
        if _normalize_label(key) in drop_set:
            continue
        out[str(key)] = value
    return out


def _prune_meta_payload(payload: Dict[str, Any], drop_set: set[str]) -> None:
    if "labels" in payload:
        payload["labels"] = _filter_str_list(payload.get("labels"), drop_set)

    for key in ("label_categories", "label_category_reasons", "label_visual_descriptions"):
        if key in payload:
            payload[key] = _filter_mapping_keys(payload.get(key), drop_set)

    parsed = payload.get("parsed_payload")
    if isinstance(parsed, dict):
        objects = parsed.get("objects")
        if isinstance(objects, list):
            parsed["objects"] = [
                item
                for item in objects
                if not (
                    isinstance(item, dict)
                    and _normalize_label(item.get("name") or item.get("label")) in drop_set
                )
            ]


def _prune_labels_payload(payload: Dict[str, Any], drop_set: set[str]) -> Tuple[List[str], List[str]]:
    before_labels = _filter_str_list(payload.get("labels"), set())
    after_labels = _filter_str_list(payload.get("labels"), drop_set)
    payload["labels"] = after_labels

    labels_per_keyframe = payload.get("labels_per_keyframe")
    if isinstance(labels_per_keyframe, dict):
        filtered: Dict[str, List[str]] = {}
        for key, value in labels_per_keyframe.items():
            filtered[str(key)] = _filter_str_list(value, drop_set)
        payload["labels_per_keyframe"] = filtered

    if "moving_labels" in payload:
        payload["moving_labels"] = _filter_str_list(payload.get("moving_labels"), drop_set)

    for key in ("label_categories", "label_category_reasons", "label_visual_descriptions"):
        if key in payload:
            payload[key] = _filter_mapping_keys(payload.get(key), drop_set)

    removed = [label for label in before_labels if _normalize_label(label) in drop_set]
    return before_labels, removed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prune mistaken Qwen labels from a video labels JSON.")
    parser.add_argument("--labels-json", type=Path, required=True, help="Path to *_labels.json")
    parser.add_argument(
        "--drop-labels",
        type=str,
        required=True,
        help="Comma-separated labels to remove, e.g. sandbox,table",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print the updated labels JSON after overwriting it",
    )
    args = parser.parse_args(argv)

    labels_json = args.labels_json.expanduser().resolve()
    if not labels_json.is_file():
        raise FileNotFoundError(f"labels json not found: {labels_json}")

    drop_labels = _parse_label_csv(args.drop_labels)
    if not drop_labels:
        raise RuntimeError("No valid labels were provided in --drop-labels.")
    drop_set = {_normalize_label(x) for x in drop_labels}

    payload = _load_json(labels_json)
    before_labels, removed = _prune_labels_payload(payload, drop_set)
    after_labels = payload.get("labels", [])

    labels_backup = _backup_file(labels_json)
    _write_json(labels_json, payload)

    meta_backup = None
    meta_path_raw = payload.get("label_category_meta")
    if isinstance(meta_path_raw, str) and meta_path_raw.strip():
        meta_path = Path(meta_path_raw).expanduser()
        if not meta_path.is_absolute():
            meta_path = (labels_json.parent / meta_path).resolve()
        else:
            meta_path = meta_path.resolve()
        if meta_path.is_file():
            meta_payload = _load_json(meta_path)
            _prune_meta_payload(meta_payload, drop_set)
            meta_backup = _backup_file(meta_path)
            _write_json(meta_path, meta_payload)

    missing = [label for label in drop_labels if label.casefold() not in {_normalize_label(x) for x in before_labels}]
    print(f"[ok] labels json updated: {labels_json}")
    print(f"[ok] backup: {labels_backup}")
    print(f"[ok] labels before: {before_labels}")
    print(f"[ok] labels after: {after_labels}")
    print(f"[ok] removed labels: {removed}")
    if missing:
        print(f"[warn] labels not found: {missing}")
    if meta_backup is not None:
        print(f"[ok] synced label_category_meta backup: {meta_backup}")

    if args.print_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
