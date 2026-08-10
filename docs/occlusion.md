# 遮挡检测 + amodal 补全(设计中)

## 问题

场景里被遮挡的物体大多是**静态的、单图、被另一个静态物体永久遮挡**(例:桌面香蕉被矿泉水瓶挡住上半截)。
相机不动 → 没有视频多视角真数据可借,这是最难的 regime:**单视角 + 永久遮挡,只能生成补全**。

问题干净拆成两半:

```
被遮挡 crop ──(A) 2D 去遮挡补全 ──→ 完整 RGBA ──(B) 单图转 3D(Hi3DGen,已有)──→ mesh
```

(B) 已解决。唯一决定质量的是 (A)。若不补,Hi3DGen 会把遮挡边界当真实轮廓 → 出畸形物体。

## 架构:不替换 Hi3DGen,做条件分支

大多数物体没被遮 → Hi3DGen 直接用。被遮的才走补全分支,按**遮挡比例**路由:

```
每个物体
  └─ 检测前端(深度排序 + amodal seg → 遮挡比例 ratio + amodal mask)
       ├─ ratio≈0    → Hi3DGen(原样)
       ├─ ratio 轻   → 对称/轮廓先验 或 FLUX.2 inpaint(锁可见像素) → Hi3DGen
       └─ ratio 中重 → AmodalGen(3D-native,绕过 Hi3DGen)
       └─ ratio 极端 → 类别检索 + 拟合
```

把"物体 → mesh"抽成统一接口(输入 RGBA + amodal mask,输出 mesh),Hi3DGen / AmodalGen 都实现它,
dispatcher 按 ratio 选 → 二者变成可 A/B 的可换 backbone,而非一次性取舍。

## 检测前端(关键:amodal 分割本身就是检测器)

amodal seg 一步同时给:**是否被遮 + 遮在哪 + 完整轮廓(amodal mask)**,而 mask 又恰好是补全后端的输入。

1. **深度排序定遮挡(便宜、必做)**:SAM3 实例 mask + 单目深度;相邻实例共享边界处,近的遮远的,该边界即遮挡边界。
2. **amodal 分割(检测+定位+出 mask 三合一)**:对可疑物体跑 pix2gestalt / amodal-SAM;`amodal/modal` 面积比即遮挡比例 → 查路由表。
3. **VLM 语义闸门(可选)**:复用 step1 Qwen,确认遮挡 + 拿类别(供对称/检索先验与 inpaint prompt)。

## 选定后端:RecGen(mesh-only,pose/scale 走统一管线)

重度遮挡格(原占位 AmodalGen/Amodal3R)定为 **RecGen**(TRI-ML,arXiv:2604.27106)。理由:它吃
**RGB-D**,而 OVOW 早已算好 depth+intrinsics(DA3/UniDepth + SAM3 mask),visible 几何被深度锚死、
只对遮挡区生成 → 身份漂移小且直接给米制 scale;重度遮挡 SOTA(超 SAM3D)。~7.3s/物体(A100,
同 Hi3DGen 量级,只作用于遮挡子集),显存 10.4GB。License=TRI-NC 非商用,与 OVOW 兼容。

**接法(关键决策):RecGen 只当 anti-occlusion mesh 生成器,顶替 Hi3DGen/Amodal3R 在 `is_occluded`
分支的位置——只取它的完整 mesh,自带的 6-DoF pose / scale 一律丢弃。**mesh 出来后一律走 OVOW 统一
管线:recover_true_scale(RoMa)→ FoundationPose → frame_track,一行不改。

- **为什么不整条走 RecGen**:它的 mesh/pose 是自己的坐标系约定,整条走要对每个物体解 RecGen 系↔OVOW 系
  相似变换,还会让"遮挡物体 RecGen-posed / 其余 FP-posed"变成异构管线,破坏统一性、污染 step10 合并与物理。
- **为什么 mesh-only 天然无缝**:FoundationPose 本就吃 mesh 并把它重配准到 OVOW 系,mesh 内部
  canonical 朝向/scale 不影响装配。RecGen 因此是 Hi3DGen 的同位替换,下游零改动。且严格优于现状
  (今天残缺轮廓喂 Hi3DGen → mesh 畸形 → FP 也崩)。
- **RecGen pose 的价值(Phase 2)**:仅当 FoundationPose 对某重遮挡物体收敛失败/置信度低时,把
  `metadata.json` 的 6-DoF pose 作 FP 的**初始化 seed**,让 FP 从该 init refine 到 OVOW 系——
  只需大致对当种子,永不采用其坐标系。

**落地(已搭骨架)**:`engine/tools/recgen_generate_glb.py`(RGB-D→mesh wrapper,独立 env 跑)+
`pipeline_core.generate_3d_via_recgen`(照 pixal3d 模板,只返回 mesh)+ `batch_scene_pipeline` 里
`OCCLUSION_BACKEND=recgen` 时路由并穿入锚帧 depth/intrinsics。两个待校准点:①RecGen depth 单位
(mm PNG vs m float32)对 OVOW depth PNG 的换算;②`recgen_rot_x_deg` 朝向对齐(首个物体目视)。

## 补全后端排序

1. **对称/几何先验(首推、最准)**:静态物体多为回转对称(瓶/杯/罐)→ 镜像可见侧填遮挡侧;落地/靠墙的接触约束(复用 step7 地面)。
2. **pix2gestalt**:专做被遮物体 amodal 补全的 diffusion,对口,当前清单里漏了它。
3. **amodal-mask 引导的 FLUX.2 inpaint(锁可见像素)**:底子最强;**当前 step19 是"自由编辑"模式 → 会重画可见区致身份漂移,应改成 mask 引导 inpaint**。
4. **AmodalGen / Amodal3D**:3D-native,留给重度遮挡。
5. RefineAnything:收尾抛光,和去遮挡正交。

## 落地顺序

1. 检测前端 + dispatcher 骨架(不依赖任何生成模型,先量化"哪些物体被遮、各 ratio 多少")。
2. 分支 A:把 step19 改成 amodal-mask 引导 inpaint + 锁可见像素 → Hi3DGen。
3. 统一 "image+mask → mesh" 接口。
4. AmodalGen 作为第二 backbone 接入,dispatcher 按 ratio 自动选。
