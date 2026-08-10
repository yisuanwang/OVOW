#!/usr/bin/env python3
"""Run the local Pixal3D demo as a OnePose-compatible GLB generator."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path


DEFAULT_REPO = Path("@OVOW_ROOT@/Pixal3D-master")
DEFAULT_MODEL_PATH = Path("@CKPTS@/public_ckpts/model/pix3d/TencentARC/Pixal3D")
DEFAULT_DINO_PATH = Path("@CKPTS@/extra/models/dinov3-vitl16-pretrain-lvd1689m")
DEFAULT_MOGE_PATH = Path("@CKPTS@/extra/MoGe2/checkpoints/moge-2-vitl-normal/model.pt")
DEFAULT_TORCH_HOME = Path("@CKPTS@/public_ckpts/model/pix3d/torch")
DEFAULT_HF_HOME = Path("@CKPTS@/public_ckpts/model/pix3d/hf_cache")
DEFAULT_NAF_REPO = DEFAULT_TORCH_HOME / "hub" / "valeoai_NAF_main"
DEFAULT_DECIMATION_TARGET = 20000
DEFAULT_TEXTURE_SIZE = 1024


def _require_path(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def _configure_env(args: argparse.Namespace) -> None:
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["ATTN_BACKEND"] = args.attn_backend
    os.environ["SPARSE_ATTN_BACKEND"] = args.attn_backend
    os.environ["TORCH_HOME"] = str(_require_path(args.torch_home, "TORCH_HOME"))
    os.environ["HF_HOME"] = str(args.hf_home.expanduser().resolve())
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(args.hf_home.expanduser().resolve() / "hub")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ["PIXAL3D_MODEL_PATH"] = str(args.model_path.expanduser().resolve())
    os.environ["DINO_MODEL_PATH"] = str(args.dino_model_path.expanduser().resolve())
    os.environ["MOGE_MODEL_PATH"] = str(args.moge_model_path.expanduser().resolve())

    # The default shell proxy on this machine breaks Hugging Face TLS. The intended
    # path here is local checkpoints, so keep this subprocess off that proxy.
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        os.environ.pop(name, None)


def _patch_dinov3_transformers() -> None:
    from transformers import DINOv3ViTModel

    if not hasattr(DINOv3ViTModel, "layer"):
        DINOv3ViTModel.layer = property(lambda self: self.model.layer)  # type: ignore[attr-defined]


def _patch_torch_hub_for_local_naf(naf_repo: Path) -> None:
    import torch.hub

    local_naf_repo = str(_require_path(naf_repo, "local NAF torch hub repo"))
    original_load = torch.hub.load

    def load(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir == "valeoai/NAF":
            return original_load(local_naf_repo, model, *args, source="local", **kwargs)
        return original_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = load


def _patch_pixal3d_glb_export(decimation_target: int, texture_size: int) -> None:
    import o_voxel.postprocess

    original_to_glb = o_voxel.postprocess.to_glb

    def to_glb(*args, **kwargs):
        kwargs["decimation_target"] = int(decimation_target)
        kwargs["texture_size"] = int(texture_size)
        return original_to_glb(*args, **kwargs)

    o_voxel.postprocess.to_glb = to_glb


def _load_pixal3d_inference(repo: Path):
    repo = _require_path(repo, "Pixal3D repo")
    inference_path = repo / "inference.py"
    _require_path(inference_path, "Pixal3D inference.py")
    sys.path.insert(0, str(repo))

    spec = importlib.util.spec_from_file_location("pixal3d_official_inference", inference_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load Pixal3D inference module from {inference_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _apply_local_paths(inference_module, args: argparse.Namespace) -> None:
    model_path = str(_require_path(args.model_path, "Pixal3D model path"))
    dino_path = str(_require_path(args.dino_model_path, "DINOv3 model path"))
    moge_path = str(_require_path(args.moge_model_path, "MoGe model file"))

    inference_module.MODEL_PATH = model_path
    inference_module.MOGE_MODEL_NAME = moge_path
    for cfg in inference_module.IMAGE_COND_CONFIGS.values():
        cfg["model_name"] = dino_path

    original_load_moge = inference_module.load_moge_model

    def load_moge_model(device: str = "cuda", model_name: str | None = None):
        return original_load_moge(device=device, model_name=model_name or moge_path)

    inference_module.load_moge_model = load_moge_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local Pixal3D image-to-GLB generator")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--model-path", "--model_path", dest="model_path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dino-model-path", type=Path, default=DEFAULT_DINO_PATH)
    parser.add_argument("--moge-model-path", type=Path, default=DEFAULT_MOGE_PATH)
    parser.add_argument("--torch-home", type=Path, default=DEFAULT_TORCH_HOME)
    parser.add_argument("--hf-home", type=Path, default=DEFAULT_HF_HOME)
    parser.add_argument("--naf-repo", type=Path, default=DEFAULT_NAF_REPO)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fov", type=float, default=-1.0)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--decimation-target", type=int, default=DEFAULT_DECIMATION_TARGET)
    parser.add_argument("--texture-size", type=int, default=DEFAULT_TEXTURE_SIZE)
    parser.add_argument("--attn-backend", default="flash_attn")
    parser.add_argument("--low-vram", "--low_vram", dest="low_vram", action="store_true", default=True)
    parser.add_argument("--no-low-vram", dest="low_vram", action="store_false")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _require_path(args.image, "input image")
    args.output.expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)

    _configure_env(args)
    _patch_dinov3_transformers()
    _patch_torch_hub_for_local_naf(args.naf_repo)
    inference_module = _load_pixal3d_inference(args.repo)
    _apply_local_paths(inference_module, args)
    _patch_pixal3d_glb_export(args.decimation_target, args.texture_size)

    inference_module.run_inference(
        image_path=str(args.image.expanduser().resolve()),
        output_path=str(args.output.expanduser().resolve()),
        seed=int(args.seed),
        manual_fov=float(args.fov),
        model_path=str(args.model_path.expanduser().resolve()),
        low_vram=bool(args.low_vram),
        resolution=int(args.resolution),
    )

    if not args.output.exists():
        raise FileNotFoundError(f"Pixal3D did not produce output: {args.output}")


if __name__ == "__main__":
    main()
