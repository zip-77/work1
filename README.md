# 基于频域感知的 AI 生成图像检测与溯源系统

本科毕业设计 · 算法模块。使用空间-频域双分支网络完成 **真实/生成图像判别** 与 **生成器溯源**，并输出频域分支 Grad-CAM 与输入频谱图。

- 空间分支：ImageNet 预训练 `ConvNeXt-T` / `ResNet18`，提取局部纹理特征
- 频域分支：FFT log 幅度谱 + 高通残差 + DCT 高频块，4 层卷积编码；高通支持盒式、4 邻域 Laplacian、SRM、guided filter
- 分类头：两分支特征 `concat` 或门控融合后经 MLP 输出 6 类；可选频率辅助头
- 类别：`real`、`dalle`、`sd21`、`sd3`、`sd35`、`sdxl`

## 当前结果

测试集 1842 张（6 类各 307 张），数据为 2000 组 Twitter 图文对，按 caption 分组划分，图像统一为 256×256。

| 模型 | 分支 | 训练增广 | Accuracy | Macro-F1 | 真伪 AUC | 鲁棒均值 |
|---|---|---|---:|---:|---:|---:|
| ResNet18 | 空间 | basic | 0.8013 | 0.8024 | 0.9847 | - |
| ResNet18 | 频率 | basic | 0.4989 | 0.4893 | 0.8798 | - |
| ResNet18 | 双分支 | basic | 0.8122 | 0.8140 | 0.9836 | - |
| ConvNeXt-T | 空间 | basic | 0.8431 | 0.8436 | 0.9926 | - |
| ConvNeXt-T | 双分支 | basic | 0.8496 | 0.8497 | 0.9931 | 0.5570 |
| ConvNeXt-T | **空间 + 增广** | robust | **0.9017** | **0.9022** | 0.9968 | 0.8848 |
| ConvNeXt-T | 双分支 + legacy | robust | 0.9007 | 0.9011 | **0.9972** | 0.8832 |
| ConvNeXt-T | 双分支 + Laplacian | robust | 0.8990 | 0.8994 | 0.9969 | **0.8855** |
| ConvNeXt-T | 双分支 + gated | robust | 0.9001 | 0.9004 | 0.9947 | 0.8779 |
| ConvNeXt-T | 双分支 + SRM+gated+aux | robust | 0.9007 | 0.9010 | 0.9945 | 0.8821 |

结论：频域分支单独使用时 6 类溯源只有 0.499，但真伪 AUC 有 0.880。优化后 6 类精度从 0.8496 到 **0.9017**，主要收益来自训练期退化增广：jpeg50 从 0.267 提到 0.879，jpeg70 从 0.284 提到 0.885，`real` 召回从 0.886 提到 0.948，`dalle` 的 F1 从 0.865 提到 0.970。

> 上表为单 seed 结果；3 seed 均值±标准差见“3 seed 重复实验”。

单 seed 下纯空间 + 增广 0.9017 与双分支 + 增广 0.9007 没有显著差异（McNemar p = 0.87）；3 seed 平均为 0.8979 vs 0.8999，只差 0.2 个点，仍在种子方差内。**当前数据上频域分支没有稳定的独立贡献，增益主要来自增广。** 这是一个需要在论文中如实报告的负结果。

## 频域信息诊断：径向谱 + SVM

为了区分“频域信息本身不存在”和“CNN 频域分支没学好”，做了一个与深度网络无关的诊断：

- 输入与 CNN 完全一致：`Resize(256) + CenterCrop(224)`，RGB 转灰度使用 0.299/0.587/0.114；
- 2D FFT 取功率谱，按半径做 64/128 档平均，半径覆盖到图像对角线最大半径 `sqrt(112²+112²)`，**包含角部频点**；
- `log1p` 后逐图去均值，`StandardScaler + RBF SVM`；
- 用 train 训练，test 测试，类别与 CNN 完全一致。

| 指标 | 径向谱 64 bins | 径向谱 128 bins | CNN 频率分支 |
|---|---:|---:|---:|
| 6 类 Accuracy | 0.5098 | 0.5228 | 0.4989 |
| 6 类 Macro-F1 | 0.5047 | 0.5179 | 0.4893 |
| 真伪 AUC | 0.8971 | 0.8992 | 0.8798 |
| 真伪 AP | 0.9716 | 0.9737 | - |

各类 F1（64 bins）：

| 类别 | F1 |
|---|---:|
| dalle | 0.770 |
| real | 0.693 |
| sdxl | 0.491 |
| sd35 | 0.422 |
| sd21 | 0.370 |
| sd3 | 0.282 |

> 修正说明：早期版本用 `min(h/2, w/2)` 作为最大半径，丢掉了半径 112–158 的角部频点；同时用完整 256×256 图计算，而 CNN 看的是中心 224×224。修正后 64 bins 从 0.4995 提到 0.5098，128 bins 从 0.5353 变成 0.5228，真伪 AUC 从 0.93 回落到 0.897–0.899。结论没有反转，但原数值确实被高估了。

结论：

1. **频域对“真/假”有信息，但没有原先估计的那么强**：修正后 AUC 0.897–0.899，只比 CNN 频率分支的 0.880 高一点。
2. **频域对“哪家生成器”信息不足**：补齐角部频点、对齐 224 输入后，6 类仍只有 0.510–0.523。说明“6 类弱”不是丢角部造成的，而是全局径向谱本身缺少生成器级判别信息。
3. 因此频域更适合做 **真伪辅助判断、频域分支 Grad-CAM、输入频谱展示**，不适合作为 6 类溯源的主特征。要做 6 类溯源，需要块级/角向频谱或残差域建模。

## 3 seed 重复实验

同一配置跑 seed 42/43/44，报告 mean ± std：

| 配置 | Accuracy | Macro-F1 | 真伪 AUC | 鲁棒均值 | jpeg50 |
|---|---:|---:|---:|---:|---:|
| 纯空间 + 增广 | 0.8979 ± 0.0036 | 0.8983 ± 0.0037 | 0.9961 ± 0.0010 | 0.8806 ± 0.0038 | 0.8717 ± 0.0064 |
| 双分支 + 增广 | **0.8999 ± 0.0008** | **0.9002 ± 0.0009** | **0.9962 ± 0.0011** | **0.8811 ± 0.0019** | **0.8737 ± 0.0057** |
| 纯频率 + 增广 | 0.5729 ± 0.0074 | 0.5720 ± 0.0081 | 0.9295 ± 0.0111 | 0.5455 ± 0.0056 | 0.5541 ± 0.0041 |

结论：

- 双分支比纯空间平均高 0.2 个点，但低于各自 seed 标准差，不能声称显著优于纯空间；逐 seed McNemar 的 p 分别为 0.87、0.15、0.76，均不显著；
- 纯频率 6 类只有 0.573，但真伪 AUC 0.930，再次说明“频域能判真假，不能分生成器”；
- 退化增广的鲁棒性收益在三个 seed 上都稳定（jpeg50 约 0.87），是当前最可靠的结论。

> 参数量口径：只统计实际参与前向的 `nn.Parameter`，不含 BN running stats 等 buffer，也不含未启用分支。纯频率约 0.79M，纯空间约 28.35M，双分支约 28.74M。旧版汇总把 buffer 和未启用的 ConvNeXt 主体算进去，导致纯频率被误报为 28.7M。

## 留一生成器开集实验

训练时去掉一个生成器（dalle / sdxl / sd35），测试时把它当未知类；3 folds 取均值±标准差。

| 分支 | 已知类 acc | Unknown AUROC | OSCR | CCR@FPR5 | real vs unknown AUC |
|---|---:|---:|---:|---:|---:|
| spatial | 0.8962 ± 0.0134 | 0.7665 ± 0.0252 | 0.7251 ± 0.0225 | 0.3429 ± 0.1266 | 0.9840 ± 0.0072 |
| both | **0.9034 ± 0.0140** | **0.7665 ± 0.0508** | **0.7283 ± 0.0409** | 0.3023 ± 0.1784 | **0.9843 ± 0.0085** |
| freq | 0.6043 ± 0.0401 | 0.6063 ± 0.0243 | 0.4211 ± 0.0119 | 0.1590 ± 0.0139 | 0.9086 ± 0.0246 |

结论：

- 双分支相对纯空间：已知类 acc +0.7 个点，unknown AUROC 完全持平（0.7665），OSCR +0.3 个点，均在 fold 方差内；
- 纯频率在开集上也明显更差（unknown AUROC 0.606，OSCR 0.421）；
- **频域分支在闭集、开集、未知生成器检测上都没有稳定优势。**
- 开集未知生成器检测本身仍有较大提升空间（AUROC 约 0.77，OSCR 约 0.73），可作为后续工作。

复现：

```bash
python src/radial_svm.py --data data/processed_2k --out runs/radial_svm --bins 64 --kernel rbf --c 10
```

输出 `metrics.json`、`confusion_matrix.png`、`radial_spectra.png`。

## 跨数据集评测（GenImage val）

数据位于 `数据/GenImage`，已解压到 `aid/data/genimage/<generator>/{ai,nature}`。评测脚本为 `src/evaluate_cross_dataset.py`，每类取 1000 张（Midjourney 可用 ai 为 928 张）。

> 数据说明：BigGAN、VQDM 的 val 完整（6000/6000）；Midjourney、SD1.4、SD1.5 目前只下载了前 3 卷 + 最后一卷，val/ai 分散在缺失的中间卷上，因此只有部分可用。0 字节文件是缺失分卷上的条目的占位，不是图片损坏。GLIDE 尚未下载，因此 L3 中暂缺 GLIDE。

### 省空间方案：只补 val 所需的卷

不必下载整套分卷。按 ZIP64 中央目录中的卷分布，补全 val 只需要 4 个卷：

| 生成器 | 已有 val/ai | 缺失 val/ai | 需要补的分卷 |
|---|---:|---:|---|
| Midjourney | 928 | 5072 | `.z69`、`.z70` |
| SD 1.4 | 4707 | 1293 | `.z29` |
| SD 1.5 | 1643 | 6357 | `.z30` |
| BigGAN | 6000 | 0 | 无需补 |
| VQDM | 6000 | 0 | 无需补 |

下载后可用单卷提取脚本，直接按中央目录的 local header offset 提取 val，不需要其他分卷，也不依赖 7za 整包解压：

```bash
python scripts/extract_genimage_volume.py \
  --volume "D:/0毕设/数据/GenImage/Midjourney/imagenet_midjourney.z69" \
  --generator Midjourney --out data/genimage
# 同样处理 .z70 / SD1.4 .z29 / SD1.5 .z30；提取完可删除对应分卷
```

如果只做当前 1000/class 协议：SD1.4（4707）和 SD1.5（1643）已经够用，只有 Midjourney 是 928；加 `--balance-classes` 可按 `min(ai, nature)` 平衡（Midjourney 928 vs 928），AUC 不受类别比例影响，无需补卷。完整 val 提取完后，可删除或外置 `数据/GenImage` 的 49GB 原始分卷，只保留 `aid/data/genimage`。

### L2 语义控制 + L3 跨生成器（clean）

| 生成器 | spatial AUC | dual AUC | freq AUC | block-DCT AUC |
|---|---:|---:|---:|---:|
| stable_diffusion_v_1_4 | 0.8080 | **0.8148** | 0.5840 | 0.8147 |
| stable_diffusion_v_1_5 | 0.7392 | 0.7425 | 0.5366 | **0.7628** |
| Midjourney | 0.7112 | **0.7223** | 0.4192 | 0.7082 |
| BigGAN | 0.5362 | 0.5693 | 0.5377 | **0.5954** |
| VQDM | **0.5402** | 0.5268 | 0.4443 | 0.5163 |

- **L2 预期 AUC 0.95+ 没有达到**：SD1.4 上双分支只有 0.8148。说明 Twitter_AI 上训练出的模型存在明显的源域/压缩域偏移，不能直接零样本迁移到 GenImage 的干净 PNG。
- 频域单分支在跨数据集上更差（0.42–0.58），再次说明全局频域特征不具备跨域泛化能力。
- 双分支在 SD1.4/1.5、Midjourney、BigGAN 上略高于空间分支（+0.3–3.3pp），但在 VQDM 上更低（−1.3pp），没有一致优势。
- block-DCT 在 BigGAN/SD1.5 上略好（0.5954 / 0.7628），但在 Midjourney/VQDM 上更差，整体仍没有稳定优势。

### L4 Midjourney 重压缩（dual）

| 条件 | AUC | AP | acc |
|---|---:|---:|---:|
| clean | 0.7223 | 0.7301 | 0.5239 |
| jpeg90 | 0.7642 | 0.7605 | 0.5555 |
| jpeg70 | 0.7620 | 0.7501 | 0.5752 |
| jpeg50 | 0.7481 | 0.7289 | 0.5882 |
| blur1.0 | 0.7744 | 0.7731 | 0.5674 |

重压缩后 AUC 反而略有上升（0.722 → 0.764–0.774）。这与“模型部分依赖压缩统计”一致：GenImage 干净 PNG 与训练时的 Twitter/JPEG 分布不一致，重压缩反而把测试图拉回训练分布。这进一步说明域偏移/压缩捷径是跨数据集掉点的主要原因。

### L5 机制验证

- 频谱对比图：`runs/cross_dataset/genimage_spectra.png`（BigGAN / VQDM 的 ai 与 nature 径向谱）。BigGAN ai 在 0.05–0.4 cycles/pixel 明显高于 nature，>0.5 后低于 nature；VQDM 则整体更低，说明频谱差异确实存在。
- 消融：BigGAN 上 dual 0.5693 vs spatial 0.5362（+3.3pp），VQDM 上 dual 0.5268 vs spatial 0.5402（−1.3pp），freq 单分支分别 0.5377 / 0.4443。
- 结论：**没有观察到“融合在周期伪影类上更好”的一致证据**；频域分支在跨域上仍是最弱的一环。

## AIDE 式块级 DCT

在 `FreqBranch` 中新增 `freq_mode=block_dct`：将灰度图切成 16×16 非重叠 patch，对每个 patch 做 DCT，分别计算低/中频带（i+j < 8）和高频带（i+j ≥ 16）的 log 幅度均值，得到两张 patch 网格能量图并插值回原尺寸；再与 FFT log 幅度谱、4 邻域 Laplacian 拼接成 4 通道输入。

| 配置 | 6 类 acc | Macro-F1 | 真伪 AUC | 鲁棒均值 | jpeg50 | BigGAN AUC | SD1.5 AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| legacy + aug（对照） | **0.9007** | **0.9011** | **0.9972** | **0.8832** | **0.8737** | 0.5693 | 0.7425 |
| block_dct + aug | 0.8985 | 0.8991 | 0.9968 | 0.8800 | 0.8730 | 0.5954 | 0.7628 |

结论：AIDE 式块级 DCT 在 BigGAN/SD1.5 上略有提升，但在闭集、鲁棒性和 Midjourney/VQDM 上没有一致优势；说明“块级 DCT 表示”不是当前数据上的瓶颈，频域分支的问题更可能是训练分布/压缩域偏移。

复现：

```bash
python src/train.py --data data/processed_2k --out runs/convnext_block_dct \
  --backbone convnext_tiny --branch both --freq-mode block_dct \
  --fusion concat --aug robust --epochs 15 --batch 32 --workers 4 --seed 42
```

复现：

```bash
python src/evaluate_cross_dataset.py --ckpt runs/convnext_legacy_robust/best.pt \
  --root data/genimage --out runs/cross_dataset/dual_clean --max-per-class 1000
python src/summarize_cross_dataset.py
python src/genimage_spectra.py --root data/genimage --generators BigGAN VQDM \
  --out runs/cross_dataset/genimage_spectra.png
```

## 优化实验与归因

2×2 消融（单 seed，融合方式 × 训练增广，均不加辅助头）：

| 配置 | 6 类 acc | 鲁棒均值 acc | 结论 |
|---|---:|---:|---|
| legacy + basic（原基线） | 0.8496 | 0.5570 | — |
| Laplacian + basic | 0.8474 | 0.5530 | 只换频域输入，无提升 |
| gated + basic | 0.8360 | 0.5611 | 只加门控，反而略降 |
| **spatial + robust** | **0.9017** | 0.8848 | 纯空间 + 增广，最强 |
| legacy + robust | 0.9007 | 0.8832 | 双分支没有超过纯空间 |
| Laplacian + robust | 0.8990 | **0.8855** | 与纯空间无显著差异 |
| gated + robust | 0.9001 | 0.8779 | 门控无额外收益 |
| gated + robust + aux | 0.8941 | 0.8747 | 辅助头反而略降 |
| SRM + gated + robust + aux | 0.9007 | 0.8821 | 最复杂方案，仍无显著优势 |

McNemar 检验：

- 原基线 0.8496 → legacy+robust 0.9007：`p = 3.25e-12`，提升显著；
- legacy+robust 0.9007 → Laplacian+robust 0.8990：`p = 0.69`，无显著差异；
- Laplacian+robust 0.8990 → SRM+gated+aux 0.9007：`p = 0.83`，无显著差异；
- 纯空间+增广 0.9017 → 双分支+增广 0.9007：`p = 0.87`，无显著差异；
- 纯空间+增广 0.9017 → SRM+gated+aux 0.9007：`p = 0.91`，无显著差异。

因此当前数据上的结论是：**训练期退化增广是唯一稳定有效的改动；Laplacian、SRM、门控、辅助头都没有超过“纯空间 + 增广”。** 如果论文要保留双分支结构，应把频域分支定位为可解释性/系统可视化组件，而不是精度贡献点。

## 对论文结论的影响

1. 不能再写“双分支显著优于纯空间”。3 seed 平均 0.8999 vs 0.8979，逐 seed McNemar 均不显著；留一生成器开集 unknown AUROC 都是 0.7665。应写成“频域分支在当前 Twitter_AI 数据上未带来统计显著增益”。
2. 频域分支的定位应改为“可解释证据 + 真伪辅助信号”：径向谱/SVM 真伪 AUC 约 0.90，纯频率分支约 0.93，但 6 类溯源只有 0.51–0.57，开集 OSCR 只有 0.42。不要写“频域提升溯源或开集”。
3. 算法章节的主贡献应改为“退化增广下的鲁棒检测”，并如实报告负结果；频域分支保留用于频域分支 Grad-CAM、频谱曲线和系统可视化。
4. 若仍要坚持“频域感知”作为核心创新，需要换更能体现频域差异的评测或建模：
   - 跨数据集：换 GenImage、UniversalFakeDetect 等，避免同源语义捷径；
   - 更强的块级/残差域建模：AIDE 式 DCT 分块评分、ReTD 式 VAE 重建残差；
   - 低数据/少样本场景：验证频域是否比空间更样本高效；
   - 只有在这些设定下频域分支仍显著优于纯空间，才能支撑“频域感知”的算法贡献。

## 论文贡献表述（建议稿）

1. 构建了空间-频域双分支的 AI 生成图像检测与溯源系统，支持 6 类闭集判别、频域分支 Grad-CAM、输入频谱展示、检测记录与统计。
2. 完成了一项受控的频域有效性研究：径向谱 + SVM 与 CNN 频域分支在 6 类上均约 0.50–0.52，但真伪 AUC 为 0.90–0.93；2×2 消融、3 seed 重复和留一生成器开集表明，双分支相对纯空间无统计显著增益。该负结果为后续频域研究提供了可复现基线。
3. 提出并验证了训练期退化增广策略（JPEG 30–100、高斯模糊 σ 0–3）：jpeg50 从 0.267 提升到 0.879，干净精度从 0.8496 提升到 0.8979–0.8999，3 seed 稳定，且不增加推理成本。
4. 建立了留一生成器开集评测协议（3 folds × 3 branches，AUROC / OSCR / CCR@FPR5），为未知生成器检测提供量化基线。
5. 完成了检测系统的工程实现与频域可视化，将算法输出、Grad-CAM、输入频谱、置信度和历史记录整合到 Web 系统。

> 如果学校对“算法创新”要求较高，建议把第 2 条明确写成“实证研究与负结果”，把第 3 条写成主方法贡献；不要为了题目好看而声称频域提升了精度或开集性能。

## 目录结构

```text
.
├── aid/
│   ├── src/
│   │   ├── model.py             # 双分支网络、FreqBranch
│   │   ├── train.py             # 训练与验证
│   │   ├── evaluate.py          # 闭集测试、混淆矩阵、真伪 AUC
│   │   ├── evaluate_robust.py   # JPEG/缩放/模糊鲁棒性
│   │   ├── predict.py           # 单图预测 + 频域分支 Grad-CAM + 输入频谱
│   │   ├── export_data.py       # 原始数据导出与分组划分
│   │   ├── radial_svm.py        # 径向谱 + SVM 频域信息诊断
│   │   ├── evaluate_open_set.py # 留一生成器开集评测（AUROC/OSCR）
│   │   ├── evaluate_cross_dataset.py # GenImage 跨数据集评测
│   │   ├── genimage_spectra.py  # GenImage 径向谱对比图
│   │   ├── summarize_seeds.py   # 3 seed 均值±标准差
│   │   ├── summarize_open_set.py# 开集结果按 fold 聚合
│   │   ├── summarize_cross_dataset.py # 跨数据集结果汇总
│   │   ├── summarize_runs.py    # 汇总各实验指标
│   │   └── smoke_test.py        # 网络结构自检
│   ├── scripts/
│   │   ├── run_2k.sh            # ResNet18 三分支批量训练/评测
│   │   ├── run_opt.sh           # 首轮四组优化实验
│   │   ├── run_ablation.sh      # 门控/增广归因消融
│   │   ├── run_seeds.sh         # 3 seed 重复实验
│   │   ├── prepare_open_set.py  # 留一生成器数据划分
│   │   ├── run_open_set.sh      # 3 folds × 3 branches 开集实验
│   │   ├── extract_genimage_val.py # 用 7za 解压 GenImage val
│   │   ├── extract_genimage_volume.py # 从单个指定分卷提取 val
│   │   ├── run_cross_dataset.sh # L2–L5 跨数据集评测
│   │   └── run_block_dct.sh     # AIDE 式块级 DCT 实验
│   ├── requirements.txt
│   ├── data/                    # 处理后数据（不纳入 Git）
│   ├── runs/                    # 日志/指标/图片纳入 Git，.pt 不纳入
│   └── wheels/                  # 离线 torch 安装包（不纳入 Git）
├── 数据/                        # 原始数据集与加载脚本（数据集不纳入 Git）
├── docs/第5章_系统设计与实现.md # 系统章节初稿
├── system/schema.sql            # MySQL 建表 DDL
├── 参考文献/                    # 文献与表格（PDF 不纳入 Git）
├── .gitignore
└── README.md
```

## 系统章节与数据库

- 系统章节初稿：`docs/第5章_系统设计与实现.md`，包含需求、四层架构、功能模块、数据库、接口、关键实现、界面与测试设计。
- MySQL DDL：`system/schema.sql`，包含 RBAC 五表、生成器字典、检测记录、批量任务、模型指标表。
- 系统明确区分“频域分支 Grad-CAM（模型解释）”与“输入频谱（非模型解释）”，并支持 `freq/spatial` 解释切换与可选门控权重。

## 环境安装

已验证环境：Windows 10/11、Python 3.12.7、CUDA 12.1、RTX 4060 Laptop 8GB。

```bash
cd aid
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

如果下载 CUDA 版 torch 较慢，可先用仓库内的离线包：

```bash
pip install --no-index --find-links wheels torch==2.5.1+cu121 torchvision==0.20.1+cu121
pip install -r requirements.txt
```

仅 CPU 环境：删掉 `requirements.txt` 中的 torch/torchvision 两行，然后执行：

```bash
pip install torch==2.5.1 torchvision==0.20.1
pip install -r requirements.txt
```

## 数据准备

原始数据为 HuggingFace `load_from_disk` 格式，需包含以下列：

`twitter_image`、`sd35_image`、`sd3_image`、`sd21_image`、`sdxl_image`、`dalle_image`、`caption`

导出为 `ImageFolder` 结构，并按 caption 的 MD5 分组划分，避免同一提示词的图像同时出现在训练集和测试集：

```bash
cd aid
python src/export_data.py --data D:/datasets/Twitter_AI --out data/processed_2k --rows 2000 --size 256
```

输出结构：

```text
data/processed_2k/
├── train/{real,dalle,sd21,sd3,sd35,sdxl}/
├── val/{real,dalle,sd21,sd3,sd35,sdxl}/
├── test/{real,dalle,sd21,sd3,sd35,sdxl}/
└── meta.csv
```

默认划分比例 7 : 1.5 : 1.5，每类训练 1388、验证 305、测试 307 张。

## 训练

```bash
cd aid
python src/train.py \
  --data data/processed_2k \
  --out runs/convnext_both \
  --backbone convnext_tiny \
  --branch both \
  --epochs 15 \
  --batch 32 \
  --workers 4
```

`--branch` 可选：

| 取值 | 含义 |
|---|---|
| `both` | 空间 + 频率双分支 |
| `spatial` | 仅空间分支 |
| `freq` | 仅频率分支 |

优化相关参数：

| 参数 | 取值 | 说明 |
|---|---|---|
| `--aug` | `basic` / `robust` | `robust` 加入 JPEG(30–100)、高斯模糊(σ 0–3)，并去掉 ColorJitter |
| `--freq-mode` | `legacy` / `laplacian` / `laplacian_srm` / `guided` | 频域高通残差的构造方式 |
| `--fusion` | `concat` / `gated` | 直接拼接或逐图门控融合 |
| `--aux-weight` | 浮点数，默认 0 | 频率分支辅助分类头的损失权重 |
| `--freq-l2` | 开关 | 频率特征 L2 归一化 |

若论文/系统需要保留频域分支与 Grad-CAM，推荐 `both + legacy + concat + robust`（3 seed 0.8999±0.0008）；若只看指标，`--branch spatial --aug robust` 为 0.8979±0.0036，两者无显著差异。

```bash
# 保留双分支与频域 Grad-CAM
python src/train.py \
  --data data/processed_2k \
  --out runs/convnext_legacy_robust \
  --backbone convnext_tiny \
  --branch both \
  --freq-mode legacy \
  --fusion concat \
  --aug robust \
  --epochs 15 \
  --batch 32 \
  --workers 4

# 只追求指标：纯空间 + 增广
python src/train.py \
  --data data/processed_2k \
  --out runs/convnext_spatial_robust \
  --backbone convnext_tiny \
  --branch spatial \
  --aug robust \
  --epochs 15 \
  --batch 32 \
  --workers 4
```

`--backbone` 可选 `convnext_tiny`、`resnet18`。批量跑 ResNet18 三分支：

```bash
bash scripts/run_2k.sh
```

复现优化实验：

```bash
bash scripts/run_opt.sh        # 首轮四组：输入/辅助头/门控/SRM
bash scripts/run_ablation.sh   # 2×2 归因消融：融合方式 × 增广
```

训练输出在 `runs/<实验名>/`：`best.pt`、`last.pt`、`args.json`、`classes.json`、`log.csv`。其中 `*.pt` 体积较大，已被 `.gitignore` 排除。

## 评测

闭集测试：

```bash
python src/evaluate.py \
  --data data/processed_2k \
  --ckpt runs/convnext_both/best.pt \
  --out runs/convnext_both/test
```

输出 `metrics.json`、`classification_report.txt`、`confusion_matrix.png`、`predictions.csv`。

鲁棒性测试：

```bash
python src/evaluate_robust.py \
  --data data/processed_2k \
  --ckpt runs/convnext_both/best.pt \
  --out runs/convnext_both/robustness
```

当前包含 7 档条件：`clean`、`jpeg90`、`jpeg70`、`jpeg50`、`resize75`、`resize50`、`blur1.0`。

汇总所有已有实验：

```bash
python src/summarize_runs.py
```

## 单图预测

```bash
python src/predict.py \
  --ckpt runs/convnext_legacy_robust/best.pt \
  --image D:/path/to/image.jpg \
  --out runs/predict
```

输出：

- `prediction.json`：预测类别、real/fake 概率、Top-3、解释方法；
- `gradcam.png`：**频域分支 Grad-CAM**，随模型和预测类别变化；
- `spectrum.png`：输入图的 FFT 频谱，仅用于展示频带结构，**不是模型解释**。

`--cam-target` 可选 `auto`（默认，优先频域分支）、`freq`、`spatial`。只有空间分支的模型会自动回退到空间 Grad-CAM。

## 快速自检

不加载数据、不训练，仅检查网络前向是否正常：

```bash
python src/smoke_test.py
```

## 已知局限与下一步

1. **频率分支没有稳定独立贡献**：3 seed 纯空间 0.8979±0.0036，双分支 0.8999±0.0008，差 0.2 个点；开集 unknown AUROC 都是 0.7665。Laplacian/SRM、门控、辅助头也都没有显著收益。
2. **频域的真实作用**：修正输入口径和半径后，径向谱/SVM 与纯频率分支的真伪 AUC 约 0.90，但 6 类溯源只有 0.51–0.57；频域适合做真伪辅助和 Grad-CAM，不适合做 6 类溯源或开集主特征。
3. **退化增广是当前主增益**：已加入 JPEG(30–100)、高斯模糊(σ 0–3)，并去掉 ColorJitter；jpeg50 从 0.267 提升到 0.879，3 seed 稳定，这是本轮最可靠的改动。
4. **开集实验已完成**：留一生成器 3 folds × 3 branches，unknown AUROC 约 0.77、OSCR 约 0.73；频域没有优势，开集本身仍有较大提升空间。
5. **跨数据集已做，域偏移明显**：GenImage SD1.4 上双分支 AUC 只有 0.8148（预期 0.95+）；Midjourney 重压缩后 AUC 反而从 0.722 升到 0.764–0.774，说明模型部分依赖压缩统计。BigGAN/VQDM 跨家族接近随机（0.53–0.57）。需要重新下载损坏分卷、补 GLIDE 和 UniversalFakeDetect 后再验证。
6. **AIDE 块级 DCT 已试**：闭集 0.8985、鲁棒均值 0.8800，与 legacy 0.9007/0.8832 持平；跨数据集只在 BigGAN/SD1.5 略好，没有一致提升。
7. **ReTD VAE 重建残差尚未做**：需要下载 SD VAE 权重并离线缓存残差图，按计划放到最后。
8. **系统端代码未纳入仓库**：已完成 `docs/第5章_系统设计与实现.md` 与 `system/schema.sql`；Vue + Spring Boot + FastAPI 代码待实现。

## 仓库约定

- 不纳入 Git：原始数据集、处理后图像、虚拟环境、离线安装包、`*.pt` 权重、参考文献 PDF。
- 纳入 Git：源代码、训练参数、日志、指标 JSON、混淆矩阵与鲁棒性曲线。
- 建议提交信息：`feat:`、`fix:`、`exp:`、`docs:`、`chore:`。
- 重要节点打标签，例如：

```bash
git tag -a v0.1-开题 -m "开题版本"
git push origin v0.1-开题
```

模型权重和数据请单独备份到移动硬盘或网盘，不要提交到 GitHub。
