# 基于频域感知的 AI 生成图像检测与溯源系统

本科毕业设计 · 算法模块。使用空间-频域双分支网络完成 **真实/生成图像判别** 与 **生成器溯源**，并输出频域热力图。

- 空间分支：ImageNet 预训练 `ConvNeXt-T` / `ResNet18`，提取局部纹理特征
- 频域分支：FFT log 幅度谱 + 5×5 高通残差 + DCT 高频块，4 层卷积编码
- 分类头：两分支特征拼接后经 MLP 输出 6 类
- 类别：`real`、`dalle`、`sd21`、`sd3`、`sd35`、`sdxl`

## 当前结果

测试集 1842 张（6 类各 307 张），数据为 2000 组 Twitter 图文对，按 caption 分组划分，图像统一为 256×256。

| 模型 | 分支 | Accuracy | Macro-F1 | 真伪 AUC | 参数量 |
|---|---|---:|---:|---:|---:|
| ResNet18 | 空间 | 0.8013 | 0.8024 | 0.9847 | 11.97 M |
| ResNet18 | 频率 | 0.4989 | 0.4893 | 0.8798 | 11.97 M |
| ResNet18 | 双分支 | 0.8122 | 0.8140 | 0.9836 | 11.97 M |
| ConvNeXt-T | 空间 | 0.8431 | 0.8436 | 0.9926 | 28.74 M |
| ConvNeXt-T | 双分支 | **0.8496** | **0.8497** | **0.9931** | 28.74 M |

结论：频域分支单独使用时 6 类溯源能力较弱（0.499），但真伪 AUC 有 0.880；双分支相对纯空间提升约 0.65 个点。后续重点不是继续堆频域特征，而是改进频域输入、给频率分支独立监督，并把频域用于压缩/后处理下的鲁棒性和未见生成器的开集判定。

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
│   ├── scripts/run_2k.sh        # ResNet18 三分支批量训练/评测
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

`--backbone` 可选 `convnext_tiny`、`resnet18`。批量跑 ResNet18 三分支：

```bash
bash scripts/run_2k.sh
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

1. **频率分支偏弱**：整图 FFT 幅度谱由语义内容主导，DCT 高频块插值后信息被稀释。计划替换为 4 邻域 Laplacian / SRM 高通，并加入块级 DCT 评分。
2. **融合方式简单**：当前为 `concat + Linear`，计划改为投影 + 门控 + LayerNorm，并给频率分支加独立辅助分类头与 L2 归一化。
3. **缺少训练期退化增广**：计划加入 JPEG(30–100)、高斯模糊(σ 0–3)、随机缩放，与鲁棒性测试条件对齐。
4. **缺少跨生成器开集实验**：计划做留一生成器（sdxl / dalle / sd35）训练，并用 energy score、类原型余弦、真图白化似然做未知生成器拒识。
5. **系统端未纳入本仓库**：Vue + Spring Boot + MySQL 的检测记录、频域热力图、统计与权限模块待补充。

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
