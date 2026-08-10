# 复现细节(README「复现」一节的补充)

主流程以 **README.md「复现(从零到出结果)」的 6 步为准**,本文只补每一步的细节、
手动替代方案和恢复方法。前置要求(GPU/驱动/CUDA/磁盘)也见 README。

## 步骤 1 细节:建环境(`environment/create_envs.sh`)

一键脚本会对三个环境分别:建 conda env → 装 torch(各自的 CUDA wheel)→ `pip install -r`
→ 编译扩展 / editable 装子包,**互不影响、可单独重跑**(`bash environment/create_envs.sh opg`)。
版本表与逐条手动命令见 [environment/README.md](../environment/README.md)——脚本失败时按表手动补装。

最常见的失败点是 **opg 的现场编译**(flash-attn / pytorch3d / FoundationPose 扩展):
- 报 `nvcc not found` → 装 CUDA Toolkit 12.1+ 并进 PATH;
- 报 arch/ABI 不匹配 → 确认 torch 是 cu121 wheel、`nvcc -V` ≥12.1;
- flash-attn 编译过慢/失败 → 可改用官方预编译 whl(对齐 cu121 + torch2.4)。

## 步骤 2 细节:`.env`

- 三个解释器路径:`create_envs.sh` 结束时已打印,直接粘贴。
- **没有 DashScope 账号?** 设 `QWEN_BACKEND="local"`,step1 改走本地 Qwen3-VL
  (图片链路默认自动从 HF 拉 `Qwen/Qwen3-VL-8B-Instruct`;国内可先用
  `masking/download_qwen3_vl_8b_hf_mirror.sh` 预下载,再以 `--qwen-model /path` 指定)。

## 步骤 4 细节:`setup.sh`(占位符本机化)

它跑 `configure.sh`,把 vendor 代码里的 `@ENGINE_DIR@`、`@OPG_PY@`、`@BLENDER_BIN@` 等
占位符展开成你 `.env` 里的实际路径。

> ⚠️ 展开是**一次性**的(configure 会拦截未填好的 `.env`)。之后若要改 `.env` 里的路径,
> 先还原再重配:`git checkout -- engine/ third_party/ masking/ && bash configure.sh`。

## 步骤 5 细节:权重

- **SAM3 是 HF gated 仓库**:需先 `huggingface-cli login` 并在 HF 页面接受 `facebook/sam3` 条款。
- RoMaV2 权重无需下载(首次运行时 torch.hub 自动拉)。
- 仅 `--recon-backbone trellis2` 才需 TRELLIS 权重:`OVOW_DL_TRELLIS2=1 bash download_ckpts.sh`(+~20GB)。
- 国内加速:`export HF_ENDPOINT=https://hf-mirror.com`。
- 脚本会自动建两个软链:`engine/checkpoints/OnePoseViaGen → ckpts/OnePoseViaGen`(引擎按相对路径找权重)、
  `third_party/sam3/checkpoints/sam3/sam3.pt → ckpts/sam3/sam3.pt`。

## 默认 backbone 说明

入口脚本默认 **`uplegacy`** = legacy/Hi3DGen 生成 + 升级版位姿链路(romav2 匹配 +
零迭代 scale 恢复 + 全部模型进程内常驻)。它需要 RoMaV2 与 Hi3DGen / SpaTrackerV2 /
FoundationPose 权重(步骤 5 已含),**不需要** TRELLIS2/CuMesh(那是 `--recon-backbone trellis2` 才用)。

## 许可说明

OVOW 为**非商业研究**发布。引擎已移除 GPL/AGPL 组件(DynamicPose、Wonder3D,均未被使用)
与禁止再分发的 Magic Leap SuperGlue/SuperPoint(已由 RoMaV2 替代);其余第三方组件
(FoundationPose、SpaTrackerV2、Motion324 等含非商业许可)随仓库分发,各自 LICENSE 已保留。
**使用即受这些非商业条款约束**,详见 `THIRD_PARTY.md` 与 `NOTICE`。

---
**说明**:本流程在原开发机已验证;首次在新机复现时,环境/CUDA 对齐(步骤 1 的现场编译)
是最可能需要按平台微调的环节,遇到问题先对照 `environment/README.md` 的版本表。
