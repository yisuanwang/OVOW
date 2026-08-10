# 架构 / 数据流 / 性能

## 流水线步骤

| step | 内容 | env / 服务 |
|---|---|---|
| 1 | Qwen 物体标注 + static/rigid/deform 分类 | API |
| 2 | SAM3 逐帧掩码 | sam3-server(常驻) |
| 3 | 构建 deform 输入(居中视频) | opg(轻量) |
| 4 | deform 网格生成 | Motion324(motion env) |
| 5 | 扫描 Motion324 输出 → manifest | 轻量 |
| 6 | 静态/刚体重建(建网格 + 位姿) | **opg-server(常驻)** |
| 7 | 地面拟合 | opg(几何) |
| 8 | deform 位姿(frame_track) | **opg-server(常驻)** |
| 10 | 合并全场景 mesh 序列 | blender |
| 13/14 | 导出全场景 GLB(pre-physics / physics) | blender |
| 17/18 | 渲染白模/贴图对比视频 | blender |
| 19 | FLUX.2 单参考编辑(amodal 补全,可选) | flux |

## 常驻服务

`run_video_batch.sh` 自动起停 opg-server + sam3-server(自带独立队列,无需配置)。
**单跑(run_image/run_video)默认走进程内,不需要也不会连 server。**

手动控制常驻服务(高级用法):

```bash
bash scripts/servers/opg_server.sh  ensure --gpu 7
bash scripts/servers/opg_server.sh  status
bash scripts/servers/opg_server.sh  stop
bash scripts/servers/sam3_server.sh ensure --gpu 7
```

`ensure` = 没在跑才起(已在跑直接复用,实现跨多次调用载一次)。
想让**单跑**复用手动起的服务,需显式导出队列(引擎判据是"队列变量非空即走 server",
且不做存活检查——server 没起时导出队列会导致提交后等待超时):
```bash
export OPG_SERVER_QUEUE=/tmp/opg_server_main_q SAM3_SERVER_QUEUE=/tmp/sam3_server_q
bash scripts/run_video.sh --name eagle --video /path/eagle.mp4
```

## 关键环境变量(均有合理默认,见 configs/paths.sh)

| 变量 | 作用 |
|---|---|
| `OPG_SERVER_QUEUE` / `SAM3_SERVER_QUEUE` | step6/8、step2 走常驻服务 |
| `OPG_MATCHER=romav2` | scale 恢复用 RoMaV2 稠密匹配 |
| `OPG_SCALE_REFINE_ITERS=0` | scale 恢复零迭代(5x 提速) |
| `OPG_ROMAV2_INPROC=1` | RoMaV2 进程内常驻 |
| `OPG_FP_RESIDENT=1` | FoundationPose 进程内单例 |
| `QWEN_BACKEND=local` | step1 标注走本地 Qwen3-VL(默认 api=DashScope;.env 可设) |

## 性能与加载次数

- 单视频全链路 ~19–22min,**几乎全是计算**(step6 ~6min + deform ~9–11min + 渲染);加载是一次性服务启动 ~1–3min。
- **常驻的收益在多视频**:重模型整批载一次 vs 每视频载。单视频常驻 ≈ 非常驻。
- 载一次(常驻):SAM3、opg 核心、RoMaV2、FoundationPose。
- 仍每视频载:Motion324 + Hunyuan(step4;motion-server 未实现)。

## 故障排查

- `server not ready`:服务还在载模型(opg ~1–3min),看服务日志。
- `motion manifest missing`(step8):step5 没跑,确保 steps 含 `5`。
- API key empty:确认 `APIKEY_FILE` 存在且含 `sk-...`;或改走离线:`.env` 设 `QWEN_BACKEND=local`。
