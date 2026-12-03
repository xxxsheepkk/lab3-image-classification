# CIFAR-10 图像分类：ResNet18 + 迁移学习 + TTA

当代人工智能实验三。任务为 CIFAR-10 十类图像分类，包含基线 CNN、CIFAR 适配 ResNet18、ImageNet 预训练微调、数据增强、Label Smoothing、多种子重复与 Grad-CAM 分析。

**实验报告（4 页 PDF）：** [report/lab3_report.pdf](report/lab3_report.pdf)

## 主要结果

| 模型 | Val Acc | Test Acc | Test + TTA |
|---|---:|---:|---:|
| Baseline CNN + ColorJitter | 92.64% | 92.38% | 93.22% |
| ResNet18 从头训练 | 94.12% | 94.44% | 94.83% |
| ResNet18 预训练 30 ep | 95.72% | 95.16% | 95.73% |
| 预训练 50 ep（提交模型 seed=42） | 95.98% | 95.77% | **96.09%** |
| seed 42/43/44 的 TTA 均值 ± 样本标准差 | — | — | **95.89% ± 0.41%** |

> 96.09% 是 seed=42 的一次观测；三次种子的 TTA 均值为 95.89% ± 0.41%，不应视为精确估计。

## 环境

```bash
conda create -n cifar10 python=3.11 -y
conda activate cifar10
pip install -r requirements.txt
# CUDA 版 PyTorch 请按官方命令安装，例如：
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

测试环境：Python 3.11、PyTorch 2.11.0+cu128、torchvision 0.26、RTX 4060 Laptop 8GB。

## 数据

```bash
python eda.py --config configs/baseline.yaml
```

`torchvision.datasets.CIFAR10(download=True)` 会自动下载并校验数据到 `./data`。仓库不包含数据文件。若官方源较慢，可手动下载官方 `cifar-10-python.tar.gz` 并解压为：

```
data/cifar-10-batches-py/{data_batch_1..5,test_batch,batches.meta}
```

## 快速开始

```bash
# 1. 数据探索
python eda.py --config configs/baseline.yaml

# 2. 小样本过拟合自检（应接近 100%）
python tools/overfit_test.py --config configs/baseline.yaml

# 3. 训练最佳模型（ImageNet 预训练 ResNet18，50 epoch）
python train.py --config configs/resnet18_pretrained_50.yaml

# 4. 测试集评估 + 水平翻转 TTA
python evaluate.py \
  --checkpoint outputs/<run_dir>/best.pt \
  --split test --tta flip
```

其他配置：

```bash
python train.py --config configs/baseline.yaml
python train.py --config configs/final.yaml
python train.py --config configs/resnet18.yaml
python train.py --config configs/resnet18_pretrained.yaml
python train.py --config configs/resnet18_pretrained_ls.yaml
python train.py --config configs/ablation_scratch_imagenet_norm.yaml
```

## 项目结构

```
.
├── configs/                  # 基线、ResNet18、预训练、消融配置
├── models/
│   ├── baseline_cnn.py       # 3 个双卷积块 + GAP
│   └── resnet_cifar.py       # 32×32 适配的 ResNet18
├── utils/
│   ├── data.py               # 分层划分、增强、DataLoader
│   ├── engine.py             # 训练/评估循环、AMP、TTA
│   ├── metrics.py            # Accuracy、Top-k、P/R/F1、混淆矩阵
│   ├── checkpoint.py         # checkpoint、CSV 日志、早停
│   ├── plot.py               # 曲线、混淆矩阵、每类准确率
│   ├── config.py / seed.py
├── tools/
│   ├── overfit_test.py       # 小样本过拟合自检
│   ├── error_analysis.py     # 误分类统计与错例网格
│   ├── gradcam.py            # Grad-CAM
│   └── summarize_runs.py     # 汇总多个训练目录
├── train.py                  # 训练入口
├── evaluate.py               # 评估入口（支持 --tta flip）
├── eda.py                    # 数据探索
├── requirements.txt
└── report/lab3_report.pdf    # 4 页实验报告
```

## 实验设置

- 数据划分：训练 45,000 / 验证 5,000 / 测试 10,000；分层抽样，`split_seed=42`。
- 测试集不参与训练与调参，仅用于最终评估与各模型对照。
- 所有训练固定随机种子并开启 `cudnn.deterministic`；每次运行保存 `resolved_config.yaml`、`environment.json`、`history.csv` 与 `best.pt`。
- 最佳模型：ImageNet 预训练 ResNet18，3×3 stem、无 maxpool，crop+flip，SGD lr=0.01，50 epoch；推理使用水平翻转 TTA。
- 预训练权重首次运行会自动下载到 torch hub 缓存（约 45MB）。

## 说明

- 主要对照实验中，预训练模型与从头训练的归一化/增强配方不同；仓库包含 `configs/ablation_scratch_imagenet_norm.yaml` 控制变量配置，报告中有相应讨论。
- 最终模型有 seed=42/43/44 三次重复；ColorJitter、Label Smoothing、控制消融等次要实验仍为单种子。
- 报告中所有指标与结果均可在本仓库代码与配置下复现。
