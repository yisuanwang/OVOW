<div align="center">

# OVOW: One Video, One World

### Turning Monocular Video into Physical 4D Scenes

<a href="https://arxiv.org/abs/2606.31388"><img src="https://img.shields.io/badge/arXiv-2606.31388-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="https://OneVideoOneWorld.github.io/"><img src="https://img.shields.io/badge/Project_Page-OVOW-green" alt="Project Page"></a>
<a href="https://arxiv.org/pdf/2606.31388"><img src="https://img.shields.io/badge/Paper-PDF-blue" alt="Paper PDF"></a>
<a href="NOTICE"><img src="https://img.shields.io/badge/License-Mixed_(research--only)-yellow" alt="混合许可：仅供研究"></a>

[English](README.md) | [中文](README_zh.md)

<img src="assets/teaser.jpg" alt="OVOW teaser: monocular video to instance-level, simulation-ready 4D mesh scenes" width="92%">

</div>

**OVOW** 是首个 **training-free** 的系统:把一段普通单目视频(或一张图片)重建成
**instance-level、simulation-ready** 的 4D 网格场景——逐物体的 3D 网格 + 位姿 + 形变动画,
合成全场景动画 GLB 与渲染对比视频。重模型(SAM3 / Hi3DGen / FoundationPose / RoMaV2)
支持**常驻服务**:批量跑时整批只载一次。

> ⚠️ **仅供非商业研究用途。** OVOW 自身代码为 MIT,但随包分发的第三方组件含非商业许可
> (NVIDIA FoundationPose、CC-BY-NC SpaTrackerV2、CC-BY-NC-SA Motion324、Meta SAM License sam3 等)。
> 使用即受各组件许可约束,详见 [NOTICE](NOTICE) 与 [THIRD_PARTY.md](THIRD_PARTY.md)。
> 因此整仓库定位为**源码可见的非商业研究发布**,而不是 OSI 定义下的开源软件发布。

## 复现(从零到出结果)

**前置**:Linux + NVIDIA GPU(建议 ≥40GB 显存,驱动 ≥550)· CUDA Toolkit 12.1+(含 `nvcc`)· conda · ~120GB 磁盘。

```bash
# 0) 取仓库
git clone https://github.com/yisuanwang/OVOW.git && cd OVOW

# 1) 建 3 个 conda 环境(自动装 torch + 依赖 + 编译 CUDA 扩展;最耗时的一步,约 30-60min)
bash environment/create_envs.sh        # 结束时打印该填进 .env 的 3 个解释器路径

# 2) 填机器配置
cp .env.example .env                   # ① 粘贴上一步打印的 3 个 python 路径
                                       # ② 填 DASHSCOPE_API_KEY;没有账号就设 QWEN_BACKEND="local"(离线)

# 3) 装 blender(渲染/合成步骤的硬依赖)
sudo apt install -y blender            # 或官方便携版 → 在 .env 里填 BLENDER_BIN

# 4) 路径本机化(把仓库里的占位符展开成你 .env 的路径;一次性,改 .env 后需先 git checkout 还原再重跑)
bash setup.sh

# 5) 下载权重(~55GB,全自动;SAM3 是 HF gated 仓库,需先 `huggingface-cli login` 并在网页同意条款)
bash download_ckpts.sh

# 6) 冒烟测试(自带预检:缺 key / blender / 环境 / 权重会直接告诉你缺什么)
bash examples/smoke_test.sh
```

哪一步卡住了看这里:环境/CUDA 对齐 → [environment/README.md](environment/README.md);
复现细节与恢复方法 → [docs/REPRODUCE.md](docs/REPRODUCE.md);
运行期报错 → [docs/architecture.md](docs/architecture.md) 末尾「故障排查」。

## 使用

```bash
# 一张图片
bash scripts/run_image.sh --image /path/x.png --out ./outputs

# 一段视频
bash scripts/run_video.sh --name eagle --video /path/eagle.mp4 --out ./outputs

# 一个文件夹的所有视频(常驻服务,模型整批只载一次)—— 大批量推荐
bash scripts/run_video_batch.sh --video-dir /path/videos --gpu 0 --out ./outputs

# 图片+视频混合、多卡、断点续跑(10 万级)
bash scripts/run_batch.sh --in /path/inputs --gpus 0,1,2,3 --out ./outputs
```

产物位置:视频在 `<out>/ws/<name>_<时间戳>/`,单图在 `<out>/image_pipeline_<时间戳>/<name>/`:
- `scene_anim_blender_physics_with_deform.glb` — 最终全场景动画 GLB
- `fullscene_deform_*_h264.mp4` — 白模/贴图渲染对比视频

## 工作原理(一览)

<div align="center">
<img src="assets/pipeline.png" alt="OVOW pipeline: VLM-guided scene decomposition → per-instance mesh reconstruction → scale & orientation recovery → per-frame pose tracking" width="95%">
</div>

| 阶段 | 内容 | 跑在哪 |
|---|---|---|
| 标注 | Qwen 物体标注 + static/rigid/deform 分类 | DashScope API 或本地 Qwen3-VL |
| 分割 | SAM3 逐帧掩码 | sam3 env(批量走 sam3-server 常驻) |
| deform 网格 | Motion324 + Hunyuan | motion env |
| 静态/刚体重建 | Hi3DGen 建网格 + FoundationPose 位姿 + RoMaV2 尺度恢复 | opg env(批量走 opg-server 常驻) |
| deform 位姿 | frame_track 逐帧位姿 | opg env(同上) |
| 合成/渲染 | 全场景 GLB 导出 + 渲染对比视频 | blender |

更多:[docs/architecture.md](docs/architecture.md)(完整步骤/数据流/性能)·
[docs/batch.md](docs/batch.md)(批量与常驻服务)·
[docs/occlusion.md](docs/occlusion.md)(遮挡补全分支,设计中)

## 引用 Citation

如果 OVOW 对你的研究有帮助,请引用:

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

## 致谢 Acknowledgements

OVOW 是在众多优秀的公开研究工作之上搭建的编排框架。衷心感谢以下项目的作者:

**核心引擎**
- [OnePoseviaGen](https://github.com/GZWSAMA/OnePoseviaGen)(*One View, Many Worlds*)— 本项目的重建引擎,OVOW 的名字亦致敬于此。

**引擎所集成 / 本项目所依赖的工作**
- [FoundationPose](https://github.com/NVlabs/FoundationPose) — 6D 物体位姿估计与跟踪(NVIDIA)
- [SpaTrackerV2 / SpatialTrackerV2](https://github.com/henry123-boy/SpaTrackerV2) — 3D 点跟踪
- [Hunyuan3D-2](https://huggingface.co/Tencent-Hunyuan/Hunyuan3D-2) — Hi3DGen 三维生成(腾讯混元)
- [TRELLIS](https://github.com/microsoft/TRELLIS) — 三维生成表示(Microsoft)
- [Depth-Anything-3 (DA3)](https://github.com/DepthAnything) — 单目深度
- [SAM 2](https://github.com/facebookresearch/sam2) / [SAM 3](https://github.com/facebookresearch/sam3) — 分割(Meta)
- [Motion324](https://github.com/Inception3D/Motion324) — 形变网格动画
- [RoMaV2](https://github.com/Parskatt/RoMaV2) — 稠密特征匹配(scale 恢复 / PnP 矫正)
- [Amodal3R](https://github.com/Sm0kyWu/Amodal3R) — 遮挡感知 3D 重建
- [BundleSDF](https://github.com/NVlabs/BundleSDF) — 位姿精化(NVIDIA)
- [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) — 度量深度估计(ETH)
- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) — 多模态标注(阿里巴巴)

各组件的许可与溯源见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 许可 License

OVOW 作者原创代码采用 **MIT** 许可(见 [LICENSE](LICENSE))。
但本发布随包分发的第三方组件含**非商业许可**,因此整仓库为**混合许可**,
并且**仅供非商业研究 / 评估用途**——
详见 [NOTICE](NOTICE) 与 [THIRD_PARTY.md](THIRD_PARTY.md)。
维护者在公开发布前还应完成 [发布检查清单](docs/RELEASE.md)。
