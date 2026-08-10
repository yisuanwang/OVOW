# OnePoseviaGen 流程说明（pipe.sh）

本文档说明 `@ENGINE_DIR@/pipe.sh` 的完整流程、模块拆分、单独运行方式、输入/输出与目的。

---

## 1. 总览

### 目标
- 输入：单个视频（包含静态物体 + 动态刚体/变形体）
- 输出：
  - 静态/动态重建结果（OnePoseviaGen 标准输出）
  - 分割 mask（Qwen + SAM3）
  - 可视化渲染视频
  - 可在 Blender 中查看的 GLB（含平面、含动画、含物理投影版本）

### 核心模块顺序
1. **Qwen 标签**（对象类别/静动态信息）
2. **SAM3 分割**（视频 mask）
3. **Motion324 形变重建**（仅 deform 类别）
4. **重建**（OnePoseviaGen pipeline.py）
5. **静态锁定**（可选，锁住静态物体姿态）
6. **平面拟合**（桌面平面）
7. **形变回场景**（尺度恢复 + 全帧 pose + world mesh 序列 + 物理同步）
8. **导出 GLB**（对齐、含平面）
9. **物理投影**（Z 方向贴地/叠放）
10. **渲染视频**（Mesh 渲染输出）

---

## 2. 一键运行（完整流程）

```bash
bash @ENGINE_DIR@/pipe.sh /path/to/video.mp4
```

常用可选环境变量：
```bash
NAME=V1
OUTPUT_ROOT=@OVOW_OUTPUTS@
CUDA_VISIBLE_DEVICES=0
LOCK_STATIC=1
FPS=10
RENDER_BG=black
EXPORT_BLENDER_GLB=1
EXPORT_PHYSICS_GLB=1
BLENDER_BIN=@BLENDER_BIN@
PLANE_NUM=5
PLANE_BOTTOM=0.03
PHYSICS_BOTTOM=0.10
PHYSICS_ITERS=2
PHYSICS_MAX_DROP=1.0
PHYSICS_ALLOW_DOWN=1
PHYSICS_CONTACT=1
```
说明：
- 当前推荐使用 `@BLENDER_BIN@`（Blender 4.2），
  `@OVOW_ROOT@/blender-5.0.0-linux-x64` 在本机依赖不完整，可能无法运行。

---

## 3. 目录结构与关键输出

以 `NAME=V1` 为例，输出根目录：
```
/outputs/
  metadata/V1_labels.json         # Qwen 标签
  masks/V1/...                    # SAM3 分割
  recon_ready/V1/pipeline_config.json
  video_pipeline_YYYYMMDD_xxxxxx/V1/
    results/result.npz            # 相机与重建结果
    objects/<obj_name>/...        # 每个物体的模型、pose、mask
    scene_point_cloud_frame_all.ply
    alignment_plane.json          # 拟合平面
    scene_anim_blender_*.glb      # GLB 导出
    scene_mesh_frames_all_world/  # 统一场景逐帧 mesh（含 deform）
    render_mesh_*.mp4             # 渲染视频
```

---

## 4. 模块拆分与单独运行方式

### 4.1 Qwen 标签（labels）
**目的**：生成物体标签 + 静动态类别信息，用于后续分割与重建。

**命令**：
```bash
@QWEN_PY@ \
  @MASKING_DIR@/qwen_sam3_video_masks.py \
  --video-path /path/to/video.mp4 \
  --mode labels \
  --output-root @OVOW_OUTPUTS@ \
  --qwen-model @CKPTS@/public_ckpts/model/Qwen3-VL-32B-Instruct \
  --keyframe-count 5 \
  --dynamic-source motion \
  --default-dynamic-category rigid \
  --batch-config @ENGINE_DIR@/config/batch_config_example_legacy.json
```

**输出**：
- `/outputs/metadata/<NAME>_labels.json`

---

### 4.2 SAM3 分割（masks）
**目的**：基于标签生成视频逐帧 mask。

**命令**：
```bash
@SAM3_PY@ \
  @MASKING_DIR@/qwen_sam3_video_masks.py \
  --video-path /path/to/video.mp4 \
  --mode masks \
  --labels-json /outputs/metadata/<NAME>_labels.json \
  --output-root @OVOW_OUTPUTS@ \
  --sam3-ckpt @SAM3_DIR@/checkpoints/sam3/sam3.pt \
  --batch-config @ENGINE_DIR@/config/batch_config_example_legacy.json
```

**输出**：
- `/outputs/masks/<NAME>/...`

---

### 4.3 重建（pipeline.py）
**目的**：生成多物体重建结果、相机轨迹。

**命令**：
```bash
cd @ENGINE_DIR@
@OPG_PY@ pipeline.py \
  --config @OVOW_OUTPUTS@/recon_ready/<NAME>/pipeline_config.json
```

**输出**：
- `/outputs/video_pipeline_*/<NAME>/results/result.npz`
- `/outputs/video_pipeline_*/<NAME>/objects/...`

---

### 4.4 静态锁定（可选）
**目的**：将静态物体固定为单一姿态（减少抖动）。

**命令**（与 pipe.sh 内置一致）：
```bash
OPG_PY=@OPG_PY@
RUN_DIR=/outputs/video_pipeline_*/<NAME>
CONFIG_JSON=/outputs/recon_ready/<NAME>/pipeline_config.json

$OPG_PY - <<'PY'
import json
from pathlib import Path
import cv2
import os

run_dir = Path(os.environ["RUN_DIR"])
config_path = Path(os.environ["CONFIG_JSON"])

with config_path.open("r", encoding="utf-8") as f:
    cfg = json.load(f)

static_names = {o["name"] for o in cfg.get("objects", []) if str(o.get("category", "")).lower() == "static"}
objects_root = run_dir / "objects"

for obj_dir in objects_root.iterdir():
    if not obj_dir.is_dir() or obj_dir.name not in static_names:
        continue
    pose_path = obj_dir / "pose_result" / "poses.json"
    if not pose_path.exists():
        continue
    poses = json.loads(pose_path.read_text())
    frame_ids = sorted(int(k) for k in poses.keys() if k.isdigit())
    if not frame_ids:
        continue
    mask_dir = obj_dir / "masks"
    best_frame = None
    best_area = -1
    if mask_dir.exists():
        for fid in frame_ids:
            mp = mask_dir / f"{fid:06d}.png"
            if not mp.exists():
                continue
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            area = int((m > 0).sum())
            if area > best_area:
                best_area, best_frame = area, fid
    if best_frame is None:
        best_frame = frame_ids[0]
    locked = {str(fid): poses[str(best_frame)] for fid in frame_ids}
    (pose_path.parent / "poses_locked.json").write_text(json.dumps(locked, indent=2))
PY
```

**输出**：
- `/objects/<obj>/pose_result/poses_locked.json`

---

### 4.5 平面拟合（桌面）
**目的**：估计桌面平面，用于对齐/投影。

**命令**：
```bash
@OPG_PY@ \
  @ENGINE_DIR@/tools/fit_plane_align.py \
  --run-dir /outputs/video_pipeline_*/<NAME> \
  --config /outputs/recon_ready/<NAME>/pipeline_config.json \
  --pcd /outputs/video_pipeline_*/<NAME>/scene_point_cloud_frame_all.ply \
  --static-only \
  --num-planes 5 \
  --bottom-percent 0.03 \
  --camera-up-prior 1 \
  --camera-up-samples 5 \
  --out /outputs/video_pipeline_*/<NAME>/alignment_plane.json
```

**输出**：
- `alignment_plane.json`

---

### 4.6 导出 GLB（对齐 + 平面）
**目的**：输出可在 Blender 打开的 GLB。

**命令**（普通对齐版）：
```bash
@OPG_PY@ \
  @ENGINE_DIR@/tools/export_scene_glb_anim.py \
  --run-dir /outputs/video_pipeline_*/<NAME> \
  --config /outputs/recon_ready/<NAME>/pipeline_config.json \
  --output /outputs/video_pipeline_*/<NAME>/scene_anim_blender_aligned_plane_v3.glb \
  --use-locked-static \
  --coord blender_zup \
  --alignment /outputs/video_pipeline_*/<NAME>/alignment_plane.json \
  --add-plane \
  --plane-z static_minz
```

---


### 4.7 形变回场景（逐帧 mesh）
**目的**：不使用 `apply_pose_anim_glb.py`，直接输出形变体的世界坐标 mesh 序列。

`pipe.sh` 当前内置流程：
1. `deform_pose_pipeline.py`：尺度恢复 + 位姿估计（推荐 `pose_mode=single_track`：单帧 register + 全序列 track，支持 `mask_stride` 对齐）
2. `deform_apply_world_pose.py`：将 `scale + poses_fp_world` 应用到每帧 `mesh_frames`
3. （可选）`physics_project_z_deform_seq.py`：对形变体逐帧 world mesh 做与静/刚体一致的 Z 向物理投影
4. `export_scene_mesh_frames.py`：导出统一场景逐帧 mesh（静态 + 刚体 + 形变）

补充（已集成到步骤 13/14 的 GLB 导出）：
- deform 导出会自动启用 **UV seam 保真**（按 OBJ 的 `v/vt` 角点语义拆分），用于避免纹理白线。

关键输出（以 `<OBJ>` 为例）：
- `/outputs/motion324_outputs/<NAME>/<OBJ>/world_mesh_frames/frame_XXXXXX.obj`
- `/outputs/motion324_outputs/<NAME>/<OBJ>/world_mesh_frames_physics/frame_XXXXXX.obj`（开启物理后）
- `/outputs/video_pipeline_*/<NAME>/scene_mesh_frames_all_world/frame_XXXXXX.obj`

---

### 4.7.1 物理前导出全场景 GLB（含 deform 动画）
**目的**：在不做 deform 物理投影前，导出一个统一 GLB：静/刚体 + 形变体动画（由 mesh 序列转 morph animation）。

**命令**：
```bash
@OPG_PY@ \
  @ENGINE_DIR@/tools/export_scene_glb_with_deform.py \
  --run-dir /outputs/video_pipeline_*/<NAME> \
  --config /outputs/recon_ready/<NAME>/pipeline_config.json \
  --motion-output-root /outputs/motion324_outputs \
  --motion-manifest /outputs/motion324_outputs/<NAME>/manifest.json \
  --deform-frames-dir world_mesh_frames \
  --output /outputs/video_pipeline_*/<NAME>/scene_anim_blender_aligned_plane_with_deform_prephysics.glb \
  --coord blender_zup \
  --alignment /outputs/video_pipeline_*/<NAME>/alignment_plane.json \
  --blender-bin @BLENDER_BIN@
```

说明：
- deform 动画输入来自 `world_mesh_frames`（物理前）。
- 若要导出物理后版本，将 `--deform-frames-dir` 改为 `world_mesh_frames_physics`。

---

### 4.7.2 物理后导出全场景 GLB（含 deform 动画）
**目的**：导出物理投影后的完整场景（静/刚体 `poses_physics.json` + deform `world_mesh_frames_physics`）。

**命令**：
```bash
@OPG_PY@ \
  @ENGINE_DIR@/tools/export_scene_glb_with_deform.py \
  --run-dir /outputs/video_pipeline_*/<NAME> \
  --config /outputs/recon_ready/<NAME>/pipeline_config.json \
  --motion-output-root /outputs/motion324_outputs \
  --motion-manifest /outputs/motion324_outputs/<NAME>/manifest.json \
  --deform-frames-dir world_mesh_frames_physics \
  --pose-name poses_physics.json \
  --output /outputs/video_pipeline_*/<NAME>/scene_anim_blender_physics_with_deform.glb \
  --coord blender_zup \
  --alignment /outputs/video_pipeline_*/<NAME>/alignment_plane.json \
  --plane-z zero \
  --blender-bin @BLENDER_BIN@
```

---


### 4.8 物理投影（Z 方向贴地/叠放，保留原始动画）
**目的**：在不破坏原始动画的前提下，让物体贴地、堆叠。

**命令**：
```bash
@OPG_PY@ \
  @ENGINE_DIR@/tools/physics_project_z.py \
  --run-dir /outputs/video_pipeline_*/<NAME> \
  --config /outputs/recon_ready/<NAME>/pipeline_config.json \
  --alignment /outputs/video_pipeline_*/<NAME>/alignment_plane.json \
  --plane-z zero \
  --bottom-percent 0.10 \
  --iters 2 \
  --max-drop 1.0 \
  --allow-down \
  --contact-objects
```

**输出**：
- `/objects/<obj>/pose_result/poses_physics.json`

---

### 4.9 导出物理 GLB（推荐用于 Blender 展示）
**目的**：输出正确叠放 + Blender 导入后 XY 平面正确对齐的 GLB。

**命令**（Y‑up 输出，Blender 默认导入后是 XY 平面）：
```bash
@OPG_PY@ \
  @ENGINE_DIR@/tools/export_scene_glb_anim.py \
  --run-dir /outputs/video_pipeline_*/<NAME> \
  --config /outputs/recon_ready/<NAME>/pipeline_config.json \
  --output /outputs/video_pipeline_*/<NAME>/scene_anim_blender_physics_projected_contact_v3_yup.glb \
  --use-locked-static \
  --pose-name poses_physics.json \
  --coord blender_zup \
  --alignment /outputs/video_pipeline_*/<NAME>/alignment_plane.json \
  --add-plane \
  --plane-z zero
```

---

### 4.10 渲染视频
**目的**：生成 mesh 渲染视频。

**命令**：
```bash
@OPG_PY@ \
  @ENGINE_DIR@/oneposeviagen/scripts/render_multi_objects.py \
  --objects_root /outputs/video_pipeline_*/<NAME>/objects \
  --intrinsics /outputs/video_pipeline_*/<NAME>/intrinsics.json \
  --rgb_dir /outputs/video_pipeline_*/<NAME>/rgb \
  --out_dir /outputs/video_pipeline_*/<NAME>/render_mesh_black \
  --background black \
  --light \
  --pose_name poses_locked.json

cd /outputs/video_pipeline_*/<NAME>/render_mesh_black
ffmpeg -y -framerate 10 -i %06d.png -c:v libx264 -pix_fmt yuv420p /outputs/video_pipeline_*/<NAME>/render_mesh_black.mp4
```

---

## 5. 常见问题（简要）

1. **Blender 中平面不是 XY？**
   - 使用 `scene_anim_blender_physics_projected_contact_v3_yup.glb` 并保持 Blender 默认导入设置。

2. **静态物体抖动？**
   - 使用 `LOCK_STATIC=1` 并导出 `poses_locked.json`。

3. **物体悬空/穿模？**
   - 调整 `PHYSICS_BOTTOM / PHYSICS_ITERS / PHYSICS_MAX_DROP`。

4. **形变物体的逐帧 pose 和刚体有什么不同？**
   - 刚体：假设形状不变，逐帧 6D pose 代表真实运动轨迹，稳定可靠。
   - 形变：每帧形状变化，估计的是“全局对齐 pose”（把变形网格整体对齐回场景），不等同于真实局部运动。
   - 结论：形变 pose 主要用于把每帧变形网格注册回场景坐标。

---

## 6. 你应该优先使用的产物

- 最终展示用：
  - `scene_anim_blender_physics_projected_contact_v3_yup.glb`
- 调试/对齐用：
  - `scene_anim_blender_aligned_plane_v3.glb`
- 渲染视频：
  - `render_mesh_black.mp4`
