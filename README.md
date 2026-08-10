<div align="center">

# OVOW: One Video, One World

### Turning Monocular Video into Physical 4D Scenes

<a href="https://arxiv.org/abs/2606.31388"><img src="https://img.shields.io/badge/arXiv-2606.31388-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="https://OneVideoOneWorld.github.io/"><img src="https://img.shields.io/badge/Project_Page-OVOW-green" alt="Project Page"></a>
<a href="https://arxiv.org/pdf/2606.31388"><img src="https://img.shields.io/badge/Paper-PDF-blue" alt="Paper PDF"></a>
<a href="NOTICE"><img src="https://img.shields.io/badge/License-Mixed_(research--only)-yellow" alt="Mixed licenses: research-only release"></a>

[English](README.md) | [中文](README_zh.md)

<img src="assets/teaser.jpg" alt="OVOW teaser: monocular video to instance-level, simulation-ready 4D mesh scenes" width="92%">

</div>

**OVOW** is the first **training-free** system that reconstructs **instance-level, simulation-ready**
4D mesh scenes from a single monocular video (or a single image): per-object 3D meshes + poses +
deformation animation, assembled into a full-scene animated GLB with rendered comparison videos.
Heavy models (SAM3 / Hi3DGen / FoundationPose / RoMaV2) support **resident serving**: loaded once
for an entire batch.

> ⚠️ **Non-commercial research use only.** OVOW's own code is MIT-licensed, but this release bundles
> third-party components under non-commercial licenses (NVIDIA FoundationPose, CC-BY-NC SpaTrackerV2,
> CC-BY-NC-SA Motion324, Meta SAM License sam3, etc.). By using it you agree to each component's
> license — see [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md).
> Consequently, the assembled repository is a **source-available research release**, not an
> OSI-approved open-source distribution.

## Reproduce (from zero to results)

**Prerequisites**: Linux + NVIDIA GPU (≥40GB VRAM recommended, driver ≥550) · CUDA Toolkit 12.1+
(with `nvcc`) · conda · ~120GB disk.

```bash
# 0) Clone
git clone https://github.com/yisuanwang/OVOW.git && cd OVOW

# 1) Create the 3 conda envs (installs torch + deps + compiles CUDA extensions;
#    the slowest step, ~30-60 min)
bash environment/create_envs.sh        # prints the 3 interpreter paths to paste into .env

# 2) Machine config
cp .env.example .env                   # ① paste the 3 python paths printed above
                                       # ② set DASHSCOPE_API_KEY, or set QWEN_BACKEND="local" (offline)

# 3) Install blender (hard dependency of the assembly/rendering steps)
sudo apt install -y blender            # or the official portable build → set BLENDER_BIN in .env

# 4) Localize paths (expands the repo's placeholders with your .env; one-shot —
#    to change .env later, `git checkout` the tree first, then rerun)
bash setup.sh

# 5) Download weights (~55GB, fully automatic; SAM3 is a gated HF repo —
#    `huggingface-cli login` and accept its terms on the web page first)
bash download_ckpts.sh

# 6) Smoke test (with preflight checks: tells you exactly what is missing —
#    key / blender / envs / weights)
bash examples/smoke_test.sh
```

If a step fails: env/CUDA alignment → [environment/README.md](environment/README.md);
reproduction details & recovery → [docs/REPRODUCE.md](docs/REPRODUCE.md);
runtime errors → the Troubleshooting section of [docs/architecture.md](docs/architecture.md).

## Usage

```bash
# A single image
bash scripts/run_image.sh --image /path/x.png --out ./outputs

# A single video
bash scripts/run_video.sh --name eagle --video /path/eagle.mp4 --out ./outputs

# All videos in a folder (resident serving: models loaded once for the whole batch) — recommended at scale
bash scripts/run_video_batch.sh --video-dir /path/videos --gpu 0 --out ./outputs

# Mixed images+videos, multi-GPU, resumable (100k-scale)
bash scripts/run_batch.sh --in /path/inputs --gpus 0,1,2,3 --out ./outputs
```

Outputs: videos under `<out>/ws/<name>_<timestamp>/`, single images under
`<out>/image_pipeline_<timestamp>/<name>/`:
- `scene_anim_blender_physics_with_deform.glb` — final full-scene animated GLB
- `fullscene_deform_*_h264.mp4` — white-model / textured rendered comparison videos

## How it works

<div align="center">
<img src="assets/pipeline.png" alt="OVOW pipeline: VLM-guided scene decomposition → per-instance mesh reconstruction → scale & orientation recovery → per-frame pose tracking" width="95%">
</div>

| Stage | What it does | Where it runs |
|---|---|---|
| Labeling | Qwen object labeling + static/rigid/deform classification | DashScope API or local Qwen3-VL |
| Segmentation | SAM3 per-frame masks | sam3 env (resident sam3-server in batch mode) |
| Deformable meshes | Motion324 + Hunyuan | motion env |
| Static/rigid reconstruction | Hi3DGen meshes + FoundationPose poses + RoMaV2 scale recovery | opg env (resident opg-server in batch mode) |
| Deformable poses | frame_track per-frame poses | opg env (same as above) |
| Assembly / rendering | Full-scene GLB export + rendered comparisons | blender |

More: [docs/architecture.md](docs/architecture.md) (full steps / data flow / performance) ·
[docs/batch.md](docs/batch.md) (batching & resident serving) ·
[docs/occlusion.md](docs/occlusion.md) (occlusion completion branch, in design)

## Citation

If you find OVOW useful for your research, please cite:

```bibtex
@article{chen2026ovow,
  title   = {One Video, One World: Turning Monocular Video into Physical 4D Scenes},
  author  = {Chen, Junhao and Zhang, Boran and Chen, Mingjin and Zhang, Henghaofan and
             Zhang, Saining and Zhu, Congcong and Zhao, Hao and Huang, Ruqi and
             Li, Zhihao and Wang, Yufei},
  journal = {arXiv preprint arXiv:2606.31388},
  year    = {2026}
}
```

## Acknowledgements

OVOW is an orchestration framework built on top of many excellent publicly released research works.
We sincerely thank the authors of:

**Core engine**
- [OnePoseviaGen](https://github.com/GZWSAMA/OnePoseviaGen) (*One View, Many Worlds*) — the
  reconstruction engine of this project; OVOW's name is also a tribute to it.

**Works integrated by the engine / depended on by this project**
- [FoundationPose](https://github.com/NVlabs/FoundationPose) — 6-DoF object pose estimation & tracking (NVIDIA)
- [SpaTrackerV2 / SpatialTrackerV2](https://github.com/henry123-boy/SpaTrackerV2) — 3D point tracking
- [Hunyuan3D-2](https://huggingface.co/Tencent-Hunyuan/Hunyuan3D-2) — Hi3DGen 3D generation (Tencent Hunyuan)
- [TRELLIS](https://github.com/microsoft/TRELLIS) — 3D generative representation (Microsoft)
- [Depth-Anything-3 (DA3)](https://github.com/DepthAnything) — monocular depth
- [SAM 2](https://github.com/facebookresearch/sam2) / [SAM 3](https://github.com/facebookresearch/sam3) — segmentation (Meta)
- [Motion324](https://github.com/Inception3D/Motion324) — deformable mesh animation
- [RoMaV2](https://github.com/Parskatt/RoMaV2) — dense feature matching (scale recovery / PnP correction)
- [Amodal3R](https://github.com/Sm0kyWu/Amodal3R) — occlusion-aware 3D reconstruction
- [BundleSDF](https://github.com/NVlabs/BundleSDF) — pose refinement (NVIDIA)
- [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) — metric depth estimation (ETH)
- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) — multimodal labeling (Alibaba)

Per-component licenses and provenance: [THIRD_PARTY.md](THIRD_PARTY.md).

## License

OVOW-authored code is released under the **MIT** license (see [LICENSE](LICENSE)).
However, third-party components bundled in this release carry **non-commercial** licenses,
so the assembled repository uses **mixed licenses** and is for
**non-commercial research / evaluation use only** —
see [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md).
Maintainers should also follow the [release checklist](docs/RELEASE.md) before publishing a snapshot.
