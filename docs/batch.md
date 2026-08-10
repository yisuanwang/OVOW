# Video → 4D Scene Batch Pipeline (Resident-Model Serving)

将一批普通视频 → 每个物体的 3D 网格 + 位姿 + 形变动画 → 合成全场景动画 GLB + 渲染对比视频。
支持**常驻模型服务**:重模型(SAM3 / Hi3DGen / FoundationPose / RoMaV2)在服务启动时**载入一次**,
一整批视频复用,跨视频零重载。

---

## 0. TL;DR(最常用)

```bash
cd "$OVOW_ROOT/engine"

# 一条命令跑一批视频(常驻服务,模型整批只载一次),输出到 wstest
bash tools/model_server/run_fullpipe_batch.sh \
     --videos input_eagle,input_blackcar,input_kitchen \
     --gpu 7 --out "$OVOW_ROOT/outputs/wstest"
```
- `--videos`:逗号分隔,名字对应 `data_vedio/<name>.mp4`
- `--gpu`:用哪张卡(默认 7)
- `--out`:输出根目录(默认 `outputs/ws`)
- 跑完自动停服务并打印每视频耗时 + 总时间。

输出在 `<out>/ws/<name>_<时间戳>_<hash>/video_pipeline_*/<name>/`:
- `scene_anim_blender_physics_with_deform.glb` ← 最终全场景动画 GLB
- `fullscene_deform_*_split10_h264.mp4` ← 白模/贴图渲染对比视频
- `objects/<obj>/`、`motion324_outputs/<name>/<obj>/pose_result/` ← 各物体网格/位姿

---

## 1. 环境

| conda env | 用途 |
|---|---|
| `opg` | 主重建(Hi3DGen/TRELLIS/深度/tracker)、scale 恢复(RoMaV2)、位姿(FoundationPose) |
| `sam3` | SAM3 分割(step2 掩码) |
| `motion` | Motion324 + Hunyuan(deform 网格生成,motion324 后端) |
| API | Qwen 物体标注(step1,走 DashScope API,无本地模型) |

API key:在 `.env` 里设 `DASHSCOPE_API_KEY`(或指向含 `sk-...` 的 `APIKEY_FILE`),脚本自动读取。
路径统一走 `configs/paths.sh` + `.env`,换机器只改 `.env`。

---

## 2. 流水线步骤

| step | 内容 | env / 服务 |
|---|---|---|
| 1 | Qwen 物体标注 + static/rigid/deform 分类 | API |
| 2 | SAM3 逐帧掩码 | sam3-server(常驻)|
| 3 | 构建 deform 输入(居中视频) | opg(轻量) |
| 4 | deform 网格生成 | Motion324(每视频载,motion env) |
| 5 | 扫描 Motion324 输出 → manifest | 轻量 |
| 6 | 静态/刚体重建(建网格 + 位姿) | **opg-server(常驻)** |
| 7 | 地面拟合 | opg(几何) |
| 8 | deform 位姿(frame_track)| **opg-server(常驻)** |
| 10 | 合并全场景 mesh 序列 | blender |
| 13/14 | 导出全场景 GLB(pre-physics / physics)| blender |
| 17/18 | 渲染白模/贴图对比视频 | blender |

---

## 3. 两种 deform 后端(开关)


---

## 4. 常驻服务(手动控制 / 进阶)

`run_fullpipe_batch.sh` 已自动起停服务。若要手动管理(例如多批共用一个常驻服务):

```bash
# opg-server(step6 + deform)
OPG_SERVER_QUEUE=/tmp/opg_q  bash tools/model_server/opg_server_ctl.sh start  --gpu 7
OPG_SERVER_QUEUE=/tmp/opg_q  bash tools/model_server/opg_server_ctl.sh status
OPG_SERVER_QUEUE=/tmp/opg_q  bash tools/model_server/opg_server_ctl.sh stop

# sam3-server(step2)
SAM3_SERVER_QUEUE=/tmp/sam3_q  bash ../Grounded_SAM2/qwen/sam3_server_ctl.sh start --gpu 7
SAM3_SERVER_QUEUE=/tmp/sam3_q  bash ../Grounded_SAM2/qwen/sam3_server_ctl.sh stop
```
`ensure` = 没在跑才起(已在跑直接复用,实现跨多次调用载一次)。

单视频手动跑(连到已起的服务):
```bash
OPG_SERVER_QUEUE=/tmp/opg_q SAM3_SERVER_QUEUE=/tmp/sam3_q DEFORM_BACKEND=motion324 \
OPG_MATCHER=romav2 OPG_SCALE_REFINE_ITERS=0 OPG_ROMAV2_INPROC=1 OPG_FP_RESIDENT=1 \
DASHSCOPE_API_KEY=$(grep -oE 'sk-[A-Za-z0-9]+' ../apikey.md|head -1) CUDA_VISIBLE_DEVICES=7 \
  bash run_steps_scene_pipeline.sh --name input_eagle \
    --video ../data_vedio/input_eagle.mp4 --out ../outputs/wstest \
    --recon-backbone uplegacy --deform-backend motion324 --new-workspace 1 \
    --deform-force-scale 1 --deform-force-poses 1  1 2 3 4 5 6 7 8 10 13 14 17 18
```

---

## 5. 关键环境变量

| 变量 | 作用 |
|---|---|
| `OPG_SERVER_QUEUE` | 设了则 step6/step8 走常驻 opg-server(否则起子进程) |
| `SAM3_SERVER_QUEUE` | 设了则 step2 走常驻 sam3-server |
| `OPG_MATCHER=romav2` | scale 恢复用 RoMaV2 稠密匹配(弱纹理更稳) |
| `OPG_SCALE_REFINE_ITERS=0` | scale 恢复零迭代(romav2 下首次已收敛,5x 提速) |
| `OPG_ROMAV2_INPROC=1` | RoMaV2 进程内常驻(避免每物体子进程冷加载) |
| `OPG_FP_RESIDENT=1` | FoundationPose 预测器进程内单例(避免每物体重建) |

(`run_fullpipe_batch.sh` / uplegacy 链路已自动设这些)

---

## 6. 非常驻批量(GPU 并行,备选)

不想用常驻服务、想多卡并行时:
```bash
bash run_all_videos.sh --videos input_eagle,input_blackcar --gpus 6,7
```
每张卡一个视频并行,每视频独立进程(模型每视频载)。适合卡多、视频少求吞吐。

---

## 7. 性能与加载次数

- 单视频全链路 ~19–22min,**几乎全是计算**(step6 建网格 ~6min + deform ~9–11min + 渲染);加载是一次性服务启动 ~1–3min。
- **常驻的收益在多视频**:重模型整批载一次 vs 每视频载。100 视频可省数小时。
- 单视频常驻 ≈ 非常驻(加载迟早付),不要指望常驻让单视频更快。

载一次的模型(常驻):SAM3、opg 核心(Hi3DGen/TRELLIS/深度/tracker)、RoMaV2、FoundationPose。
**仍每视频载**:Motion324 + Hunyuan(step4;motion-server 未实现)。

---

## 8. 故障排查

- **`server not ready`**:服务还在载模型(opg ~1–3min)。看队列目录下的 `opgserver_main_*.log`。
- **`motion manifest missing`(step8)**:step5 没跑。确保 steps 含 `5`。
- **API key empty**:确认 `apikey.md` 存在且含 `sk-...`。
- GPU 占用:`nvidia-smi`;服务停不掉:`opg_server_ctl.sh stop` 或 `pkill -f opg_server.py`。

---

## 9. 文件索引

```
run_steps_scene_pipeline.sh        单视频流水线(所有 step + DEFORM_BACKEND/SERVER 开关)
run_all_videos.sh                  非常驻 GPU 并行批量
tools/model_server/
  run_fullpipe_batch.sh            ★ 常驻批量主入口
  opg_server.py / opg_server_ctl.sh  opg 常驻服务 + 生命周期
  ipc.py / client.py               文件队列 IPC + 客户端
masking/sam3_server_ctl.sh               sam3 常驻服务
```
```
