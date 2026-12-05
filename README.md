# rwkv8-anima

基于 RWKV-8 的动漫图像生成模型。

## 定位

RWKV-8（Heron）在时间混合上沿用 RWKV-7 的结构，由若干可叠加的机制构成。官方公布的特性有三项：DeepEmbed（2025 年 5 月）、DeepEmbedAttention（2025 年 6 月）、ROSA（2025 年 10 月）；至 2025 年 11 月，整套架构仍处于实验阶段。官方材料明确说明 ROSA 是能加到任意模型上的组件，演示实现命名为 RWKV7+ROSA，因此实现 DeepEmbed 即可按官方口径称为 RWKV-8。

本项目实现 DeepEmbed、ROSA 与 DeepEmbedAttention 三项。

DeepEmbed：每层 FFN 按输入 token 索引取一个可学习向量，乘到该层 FFN 输出上，即 `out * deepemb(idx)`。向量按 1 初始化，训练起点等价于不加调制。

ROSA：把在线后缀自动机对每个位置给出的下一 token 预测，经一张嵌入表映射后加到主干输入上，与官方 `251016_rosa_1bit_run.py` 中 `Emb_ROSA` 的用法一致。预测结果只依赖该位置及之前的 token，不构成对目标的泄漏。

DeepEmbedAttention（DEA）：按公开结构定义实现的单头因果注意力。查询投影到 256 维；键与值先各投影到 32 维，再由升维矩阵与按 token 索引的嵌入相乘重建为 256 维键、D 维值。32 维低秩投影省的是投影矩阵参数，缓存按重建后的完整维度计算，每 token 每层 1024 个值。每层并联一个头，输出加回残差流，12 层全部启用，不设滑动窗口。

DeepEmbed 与 DEA 的按 token 索引嵌入表取满秩，不做低秩分解；词表扩张时按参数预算直接加宽词表，表达力优先。

图像先经矢量量化压缩为离散码，再由主干以标签为条件逐 token 生成，最后解码回像素。

## 结构

```text
src/anima/
  rwkv8/block.py         RWKV-8 单块：WKV-7 时间混合 + 通道混合，带 DeepEmbed 调制
  rwkv8/wkv7_chunked.py  WKV-7 广义 delta 规则的分块并行计算
  rwkv8/rosa.py          在线后缀自动机与它的嵌入层
  rwkv8/dea.py           DeepEmbedAttention：带 KV 缓存的因果注意力
  rwkv8/model.py         统一词表的自回归语言模型
  tokens.py              词表布局与 IMG_START / IMG_END / GRID 标记
  vq/vqvae.py            矢量量化自编码器（全卷积，压缩倍率 16，码本 16384）
  vq/perceptual.py       感知损失（VGG16 多尺度特征距离）
  data/buckets.py        比例分桶与分桶组批
  data/prepare.py        分片整理：保留比例、按长边缩放
  data/dataset.py        像素数据集、变长码数据集
  train_vq.py            第一阶段：训练分词器
  train_ar.py            第二阶段：训练自回归主干
  sample.py              标签 → 图像
configs/                 训练配置
tests/                   形状、因果性、分桶与分块—串行数值一致性测试
```

序列形态随任务而定，四种形态共用一份词表：

```
T2T  [BOS, 文本…, SEP, 文本…, EOS]
T2I  [BOS, 文本…, SEP, IMG_START, GRID, 码…, IMG_END, EOS]
I2T  [BOS, IMG_START, GRID, 码…, IMG_END, SEP, 文本…, EOS]
I2I  [BOS, IMG_START, GRID, 码…, IMG_END, SEP, 文本…, SEP, IMG_START, GRID, 码…, IMG_END, EOS]
```

词表依次为共享码字 `[0, 16384)`、BOS、SEP、EOS、PAD、IMG_START、IMG_END、四个网格标记、标签词。模态没有专属嵌入，图像段靠 IMG_START 与 IMG_END 划定边界，这是模型能够连续生成图文交错序列的前提。损失只计图像码、IMG_END 与 EOS。

## 多尺寸支持

图像不再统一裁成方图。整理阶段按长边 576 缩放并保留原始比例，训练阶段按比例桶裁切到目标尺寸，因此同一套权重可以生成多种比例。

比例桶以码网格 `(高, 宽)` 定义，像素尺寸等于网格乘以压缩倍率。当前四桶为 `32×32`、`24×32`、`32×24`、`18×32`，对应 512px 方图、横图与两种竖图。序列长度随网格面积变化，约 580 至 1,024 个 token，由 `BucketBatchSampler` 按桶分组出批，保证同一批内尺寸一致。

## 量化器与码本维护

编码器输出的幅值不受约束时，MSE 形式的码本损失在训练初期会被放大，码本跟不上编码器的量级，大量 token 挤在少数码上，困惑度塌到个位数，总损失持续上升。

量化器因此按余弦相似度实现：编码器输出与码本向量都归一到单位球面后取最近邻。单位球面把两者的幅值固定，量化的残差稳定在 1e-2 量级。

码本按指数移动平均更新，不接收梯度。每批统计各码字的样本数与归一化向量之和，以 0.99 的衰减并入累积量，再除以累积样本数并归一化回球面写回码本。梯度只经承诺项回到编码器。累积样本数占全体的比例低于 `restart_threshold` 份额的码字判定为死码，用当前批的编码器输出重置，同时写入累积量，防止下一批重复重置。累积量属于训练期状态，不进状态字典；续训时从零重新累积，单批即可覆盖到当前分布。

重建损失以逐像素 L1 为基础。L1 的最优解是逐像素中位数，高频细节被系统性抹平，因此另加感知损失：取预训练 VGG16 的 relu1_2、relu2_2、relu3_3、relu4_3 四处特征，按 1/32、1/16、1/8、1/4 加权求 L1 距离，权重 0.2 计入总损失。特征网络冻结并始终处于推理模式，批归一化使用预训练统计量。检查点按 L1 重建损失挑选，与是否启用感知损失无关，两轮之间可比。

## 增量推理

训练时整段序列一次前向，生成时逐 token 前向。后者需要把三处状态沿时间推进：

- 时间混合：WKV 的递归状态 `(B, H, C, C)`，每步只按值通道缩放一次，代价与序列长度无关，见 `wkv_step`。
- token shift：时间混合与通道混合各有一处取上一位置输入的插值，缓存 `ln1(x)` 与 `ln2(x)` 即可。
- DEA：每层缓存已生成位置的键与值；`(B, 1024, 256)` 与 `(B, 1024, 768)` 在 12 层、fp32 下约 50 MB。
- ROSA：`ROSAState.push` 逐步推进在线后缀自动机，每 token 常数均摊代价，不必重扫历史。

`tests/test_incremental.py` 固定了增量路径与整段前向的 logits 一致（误差小于 1e-4）。同批样本共享前缀长度，`generate_batch` 一次推进整批状态。

## 环境与设备

项目由 uv 管理，torch 按硬件后端装成互斥的可选组：

```powershell
uv sync --extra cuda   # NVIDIA
uv sync --extra rocm   # AMD
uv sync --extra cpu    # 仅 CPU
```

可选组在 `pyproject.toml` 中声明为两两互斥，索引策略取 `unsafe-best-match`。ROCm 轮子的元数据声明了仅 Linux 发布的 triton 依赖，已用 `tool.uv.dependency-metadata` 按实际依赖集重新声明。Apple MPS 与 Intel XPU 使用各自官方发布的 torch 轮子，装好后无需改配置。

感知损失依赖 torchvision，`cuda` 与 `cpu` 两个可选组已包含。ROCm 官方索引的 torchvision 版本与当前锁定的 torch 不一致，Windows 上装进去会在导入时报算子缺失，因此 ROCm 组不含该项：需要感知损失时按同一 ROCm 版本自行安装 torchvision，否则把 `perceptual_weight` 设为 0 只用 L1。

设备按 CUDA、ROCm、XPU、MPS、CPU 的顺序自动选择，也可在配置里用 `device` 显式指定。ROCm 版的 PyTorch 把 AMD 显卡暴露在 `torch.cuda` 命名空间下，设备类型同样是 `cuda`，代码用 `torch.version.hip` 区分这两个后端并在日志中标明。

混合精度由设备能力决定：

| 后端 | 精度 | 梯度缩放 |
|---|---|---|
| CUDA | bf16，不支持时 fp16 | 仅 fp16 启用 |
| ROCm | bf16，gfx90a 以前退到 fp16 | 仅 fp16 启用 |
| XPU | bf16，不支持时 fp16 | 仅 fp16 启用 |
| MPS | fp16 | 启用 |
| CPU | fp32 | 不启用 |

WKV 分块求解在缺少三角求解算子的后端上退回通用线性求解。

`tests/test_device.py` 在 CPU 上覆盖分词器训练、主干前向反向与批量生成，`tests/test_incremental.py` 覆盖增量推理与整段前向的一致性。

## 时间混合的实现

WKV-7 的广义 delta 规则里，状态更新含 `-(S·kk)(kk·a)^T` 这一项，状态与自身相关，逐 token 递推无法化简为前缀和。逐时间步实现会退化成 T 步 × 层数的串行小算子，算力利用率很低。

`wkv7_chunked.py` 把块内计算改写为矩阵乘：记 Λ 为块内累积衰减、ũ = u/Λ、ṽ = v/Λ，则

    ũ_i = S₀k_i - Σ_{j<i}(c_j·k_i)ũ_j + Σ_{j<i}(κ_j·k_i)ṽ_j
    y_i = Λ_i ⊙ [S₀r_i - Σ_{j≤i}(c_j·r_i)ũ_j + Σ_{j≤i}(κ_j·r_i)ṽ_j]

块内是一次严格下三角求解加若干矩阵乘，块间按块传递状态，串行迭代次数从 T 降到 T/块长。

数值上限由 ṽ 的放大倍数决定，其上界是 Λ⁻¹，w 的下界为 exp(-1/√e) ≈ 0.545。块长 48 时通道上界升到 1e13 量级，两项大数相减造成灾难性抵消：实测主干第 2 轮第 479 步损失由 2.94 直接跳到 NaN，此后无法恢复。因此块内累计对数衰减截到下限 −10，把放大倍数限制在 2.2e4，实测最坏衰减（全通道取 0.545、序列 96）下输出与梯度都保持有限，见 `tests/test_wkv7_chunked.py`。截断只降低块内极短记忆通道对约 16 步以前位置的区分度，块间状态传递照常携带长程信息；长序列下块长仍取 48，块数降到块长 16 时的三分之一，省下大量小算子调度开销。

长序列的激活显存由逐块梯度检查点控制：主干每个块在反向时重算前向，512px、1024 码、批 12 的峰值显存约 12 GB。

## ROSA 的接入

`rosa.py` 按官方伪代码实现在线后缀自动机：对每个位置，找到已出现过的最长后缀，输出该后缀上次出现位置之后的那个 token，找不到则输出 -1。该算子无参数、不可导，只依赖离散 token 序列。

实测对齐关系为：位置 i 的输出是对 `x[i+1]` 的预测，且只依赖 `x[:i+1]`。位置 i 的输入本就包含 `x[:i+1]`，因此这是模型可自行计算的确定性特征，与目标无关。训练时把它加在输入嵌入上，梯度只流经那张嵌入表；嵌入按 0 初始化，训练起点等价于不启用该特征。

`tests/test_rosa.py` 用定义级暴力枚举做对照，覆盖重复片段、周期序列与 120 条随机序列。计算成本在 1053 token 上约 0.5 ms 每条，数据集侧会缓存结果。

## 流程

```powershell
# 1. 分片 → 保留比例的图片与标签
uv run --no-sync anima prepare data/raw/data-0000.tar --out data/dataset --parquet data/meta/danbooru2026-posts.parquet --long-side 576 --min-short-side 288

# 2. 训练分词器
uv run --no-sync anima train-vq --config configs/vq.yaml

# 3. 全量编码为离散码缓存
uv run --no-sync anima encode --checkpoint out/vq/best.pt

# 4. 训练自回归主干
uv run --no-sync anima train-ar --config configs/ar.yaml

# 5. 采样，按码网格指定比例
uv run --no-sync anima sample --checkpoint out/ar/last.pt --vq-checkpoint out/vq/best.pt --prompt "1girl, solo, smile" --grid 32x32 --num 8
```

`scripts/pipeline.py` 串起后四步，`scripts/run_remote.sh` 在训练机上一次性完成补分片、整理与训练，`scripts/bench_gpu.py` 按比例桶测步时，`scripts/bench_generate.py` 测逐张生成耗时，`scripts/vq_smoke.py` 用 128px 数据做量化器收敛冒烟。

## 规模与吞吐

统一词表 26,394 个 token，即共享码字 16,384、结构标记 10 个、标签 10,000 个。主干 16 层、1,024 维，全层启用 DeepEmbed 与 DeepEmbedAttention，两者的按 token 表取满秩，总参数 1,320.2M：词嵌入与输出头各 27.0M，DeepEmbed 表 16 × 26,394 × 1,024 共 432.4M，DEA 表 16 × 26,394 × 1,280 共 540.5M，DEA 的投影层 22.5M，其余主干与 ROSA 共 270.5M。

5090 上 bf16 混合精度、批 12、序列 622 至 1,070 token 的实测为 1.03 秒/步，约 9,500 token/s，单轮 12,332 步约 3.5 小时。固定 1,070 token 的合成批峰值 25.4 GiB，实际训练中加上显存碎片与常驻进程占用约 30.7 GiB，31.35 GiB 的卡上余量不足 1 GiB，启动时须设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。

规模上限由显存决定：20 层 1,024 维、1,630M 的配置在批 8 下即 OOM；12 层 1,024 维、1,010M 在批 16 下峰值 20.8 GiB，可作为放宽批次时的备选。

## 数据

Danbooru2026（`nyanko-devs/danbooru2026`，MIT，图像版权归原作者）：图像在 1000 个 tar 分片内，标签与分级在 `metadata/posts-snapshot.parquet`（3.81 GB，1174 万行），按 post_id 关联。四个分级全部纳入训练，仅剔除涉及未成年角色的标签。长边 576、短边下限 288 的整理口径下，前 15 个分片得到 151,033 张样本，共 1.20 亿个码，平均每张 796 个。标签词表按出现次数不少于 20 次、最多 10,000 个截取，覆盖全部标签出现次数的 94.9%。

国内直连 huggingface.co 会 SSL 失败，脚本使用 `hf-mirror.com`。

## 阶段规划

| 阶段 | 目标 | 状态 |
|---|---|---|
| 一 | 分词器与自回归管线跑通，128px 可出图 | 已完成 |
| 二 | 统一多模态：共享码本（压缩倍率 16、码本 16384）、单一词表、交错序列 | 进行中 |
| 三 | 以 512 码网格为条件的上采样，输出 720p 与 1080p | 待定 |
