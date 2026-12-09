# 基于频域感知的 AI 生成图像检测与溯源系统

本科毕业设计 · 算法模块。使用空间-频域双分支网络完成 **真实/生成图像判别** 与 **生成器溯源**，并输出频域热力图。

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

**但纯空间 + 增广 0.9017 与双分支 + 增广 0.9007 没有显著差异（McNemar p = 0.87）。这意味着当前数据上频域分支没有独立贡献，增益全部来自增广。** 这是一个需要在论文中如实报告的负结果。

## 优化实验与归因

2×2 消融（融合方式 × 训练增广，均不加辅助头）：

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

1. 不能再写“双分支显著优于纯空间”。应写成“频域分支在当前 Twitter_AI 6 类数据上未带来统计显著增益”。
2. 算法章节的主贡献应改为“退化增广下的鲁棒检测”，并如实报告负结果；频域分支保留用于频域热力图、分支门控可视化和系统功能。
3. 若仍要坚持“频域感知”作为核心创新，需要换更能体现频域差异的评测或建模：
   - 留一生成器开集：训练时去掉 sdxl/dalle/sd35，测试未见生成器；
   - 跨数据集：换 GenImage、UniversalFakeDetect 等，避免同源语义捷径；
   - 更强的块级频域建模：AIDE 式 DCT 分块评分、ReTD 式 VAE 重建残差；
   - 只有在这些设定下频域分支仍显著优于纯空间，才能支撑“频域感知”的算法贡献。

## 目录结构

```text
.
├── aid/
│   ├── src/
│   │   ├── model.py             # 双分支网络、FreqBranch
│   │   ├── train.py             # 训练与验证
│   │   ├── evaluate.py          # 闭集测试、混淆矩阵、真伪 AUC
│   │   ├── evaluate_robust.py   # JPEG/缩放/模糊鲁棒性
│   │   ├── predict.py           # 单图预测 + FFT 热力图
│   │   ├── export_data.py       # 原始数据导出与分组划分
│   │   ├── summarize_runs.py    # 汇总各实验指标
│   │   └── smoke_test.py        # 网络结构自检
│   ├── scripts/
│   │   ├── run_2k.sh            # ResNet18 三分支批量训练/评测
│   │   ├── run_opt.sh           # 首轮四组优化实验
│   │   └── run_ablation.sh      # 门控/增广归因消融
│   ├── requirements.txt
│   ├── data/                    # 处理后数据（不纳入 Git）
│   ├── runs/                    # 日志/指标/图片纳入 Git，.pt 不纳入
│   └── wheels/                  # 离线 torch 安装包（不纳入 Git）
├── 数据/                        # 原始数据集与加载脚本（数据集不纳入 Git）
├── 参考文献/                    # 文献与表格（PDF 不纳入 Git）
├── .gitignore
└── README.md
```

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

若论文/系统需要保留频域分支与热力图，推荐 `both + legacy + concat + robust`（0.9007）；若只看指标，`--branch spatial --aug robust` 最高（0.9017），两者 McNemar `p = 0.87`，统计上无差异。

```bash
# 保留双分支与频域热力图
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
  --ckpt runs/convnext_both/best.pt \
  --image D:/path/to/image.jpg \
  --out runs/predict
```

输出 `prediction.json`（预测类别、real/fake 概率、Top-3）和 `heatmap.png`（FFT log 幅度谱叠加原图）。

## 快速自检

不加载数据、不训练，仅检查网络前向是否正常：

```bash
python src/smoke_test.py
```

## 已知局限与下一步

1. **频率分支没有独立贡献**：整图 FFT 幅度谱由语义内容主导，纯频率 6 类只有 0.499；Laplacian/SRM 在增广之上没有显著收益。纯空间+增广 0.9017 已与双分支 0.9007 持平，块级 DCT 评分尚未实现。
2. **融合与辅助监督**：门控融合、频率辅助头、L2 归一化都已实现并做过消融，在当前 2000 组数据上没有稳定收益，最终不采用。
3. **退化增广是当前主增益**：已加入 JPEG(30–100)、高斯模糊(σ 0–3)，并去掉 ColorJitter；干净精度和 7 档鲁棒性同时提升，这是本轮唯一稳定有效的改动。
4. **缺少跨生成器开集实验**：下一步做留一生成器（sdxl / dalle / sd35）训练，并用 energy score、类原型余弦、真图白化似然做未知生成器拒识。
5. **压缩捷径风险**：训练和测试都来自同一 Twitter 数据源，JPEG 增广可能让模型学到“压缩程度”而不是“生成指纹”。需要用未见生成器或跨数据集数据做一次独立验证。
6. **系统端未纳入本仓库**：Vue + Spring Boot + MySQL 的检测记录、频域热力图、统计与权限模块待补充。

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
