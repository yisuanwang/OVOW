#!/usr/bin/env python3
"""Batch-render every scene_* folder in a OnePoseviaGen batch run."""

from __future__ import annotations

import argparse
import fnmatch
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


def _parse_scene_tokens(tokens: Optional[Sequence[str]], prefix: str) -> List[str]:
    if not tokens:
        return []
    normalized: List[str] = []
    for raw in tokens:
        token = (raw or "").strip()
        if not token:
            continue
        if token.startswith(prefix):
            normalized.append(token)
            continue
        lowered = token.lower()
        if lowered.startswith("scene"):
            stripped = token[5:]
            if stripped.startswith("_"):
                stripped = stripped[1:]
            token = stripped
        if token.isdigit():
            normalized.append(f"{prefix}{int(token):02d}")
        else:
            normalized.append(raw)
    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Iterate through every scene_* folder inside a batch directory and "
            "invoke each scene's render_combined_mesh.py."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--batch-dir",
        type=Path,
        required=True,
        help="Path to OnePoseviaGen/temp_local/batch_run_xxxxxxx directory.",
    )
    parser.add_argument(
        "--scene-pattern",
        default="scene_*",
        help="fnmatch-style pattern for sub-folders that should be rendered.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional whitelist of scene names or numeric ids to render.",
    )
    parser.add_argument(
        "--skip",
        nargs="*",
        default=None,
        help="Optional blacklist of scene names or numeric ids to ignore.",
    )
    parser.add_argument(
        "--render-script",
        default="render_combined_mesh.py",
        help="Relative script name searched inside every scene directory.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter used to launch each render script.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print the commands that would run without rendering.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Abort on the first failed scene instead of continuing.",
    )
    parser.add_argument(
        "--render-args",
        nargs=argparse.REMAINDER,
        help=(
            "Arguments forwarded verbatim to render_combined_mesh.py. "
            "Example: --render-args --frame-index 10 --use-high-mesh"
        ),
    )
    return parser.parse_args()


def find_scene_dirs(
    batch_dir: Path,
    pattern: str,
    only_tokens: Optional[Sequence[str]],
    skip_tokens: Optional[Sequence[str]],
) -> List[Path]:
    if not batch_dir.exists():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir}")
    if not batch_dir.is_dir():
        raise NotADirectoryError(f"{batch_dir} is not a directory")
    prefix = "scene_"
    only = set(_parse_scene_tokens(only_tokens, prefix))
    skip = set(_parse_scene_tokens(skip_tokens, prefix))
    dirs = []
    for entry in sorted(batch_dir.iterdir()):
        if not entry.is_dir():
            continue
        if not fnmatch.fnmatch(entry.name, pattern):
            continue
        if only and entry.name not in only:
            continue
        if entry.name in skip:
            continue
        dirs.append(entry)
    return dirs


def build_command(
    python_exec: str,
    script_path: Path,
    scene_dir: Path,
    extra_args: Optional[Sequence[str]],
) -> List[str]:
    cmd = [python_exec, str(script_path), "--scene-dir", str(scene_dir)]
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def render_scene(
    scene_dir: Path,
    script_name: str,
    python_exec: str,
    render_args: Optional[Sequence[str]],
    dry_run: bool,
) -> Tuple[bool, str]:
    script_path = scene_dir / script_name
    if not script_path.exists():
        return False, f"{script_path.name} not found"
    cmd = build_command(python_exec, script_path, scene_dir, render_args)
    pretty = " ".join(shlex.quote(part) for part in cmd)
    print(f"[{scene_dir.name}] {pretty}")
    if dry_run:
        return True, "dry-run"
    result = subprocess.run(cmd, cwd=str(scene_dir))
    if result.returncode == 0:
        return True, "ok"
    return False, f"exit code {result.returncode}"


def main() -> int:
    args = parse_args()
    render_args = args.render_args or []
    try:
        scene_dirs = find_scene_dirs(args.batch_dir.resolve(), args.scene_pattern, args.only, args.skip)
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(exc)
        return 1
    if not scene_dirs:
        print("No scene directories matched the given filters.")
        return 1

    successes: List[str] = []
    failures: List[Tuple[str, str]] = []
    for scene_dir in scene_dirs:
        ok, message = render_scene(
            scene_dir=scene_dir,
            script_name=args.render_script,
            python_exec=args.python,
            render_args=render_args,
            dry_run=args.dry_run,
        )
        if ok:
            successes.append(scene_dir.name)
        else:
            failures.append((scene_dir.name, message))
            print(f"  -> Failed: {message}")
            if args.stop_on_error:
                break

    print("\nSummary")
    print("-------")
    if successes:
        print(f"Rendered ({len(successes)}): {', '.join(successes)}")
    if failures:
        failed_str = ", ".join(f"{name} ({reason})" for name, reason in failures)
        print(f"Failed ({len(failures)}): {failed_str}")
    else:
        print("All scenes rendered successfully.")
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
