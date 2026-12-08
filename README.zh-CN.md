# Vestra：服饰图像分类基准

[English](README.md) | **简体中文**

[![在线演示](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E6%BC%94%E7%A4%BA-%E6%B5%8F%E8%A7%88%E5%99%A8%E5%8D%B3%E5%8F%AF%E8%AF%95-2F6BFF?style=flat-square)](https://borealisalastor-byte.github.io/ai-vision-lab/)
[![准确率](https://img.shields.io/badge/%E6%B5%8B%E8%AF%95%E5%87%86%E7%A1%AE%E7%8E%87-92.28%25-12B76A?style=flat-square)](#实验结果)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?style=flat-square)](https://www.tensorflow.org/)
[![ONNX](https://img.shields.io/badge/%E6%8E%A8%E7%90%86-ONNX%20%2B%20WebAssembly-005CED?style=flat-square)](https://onnxruntime.ai/)

一个可以直接上手的服饰分类项目：上传一张图片，模型**完全在你的浏览器里**通过 ONNX Runtime Web 完成推理，不经过服务器、不上传图片、不需要接口密钥。演示背后是一套可复现的基准实验，在 Fashion-MNIST 上对比三种传统机器学习基线与三种 CNN 变体。

**在线体验：** https://borealisalastor-byte.github.io/ai-vision-lab/

---

## 这个项目有什么不一样

- **就在你设备上跑。** 3.4 MB 的 ONNX 模型只需下载一次，之后每次预测都在本地 CPU 上通过 WebAssembly 完成，图片不会离开设备。
- **不是一个数字的演示。** 三个传统基线、基础 CNN、微调 CNN、SE 注意力 CNN，以及按验证集调权的集成模型，全部在同一个 10,000 张测试集上评估。
- **端到端可复现。** 一条命令训练、一条命令评估、一条命令导出浏览器模型，并且 ONNX 导出会与 Keras 数值对拍（最大误差小于 1e-6）。
- **诚实的误差分析。** 说明模型在哪里失败：衬衫 / 外套 / 套头衫的混淆是分辨率问题，不是容量问题。

## 本地运行演示

```bash
git clone https://github.com/borealisalastor-byte/ai-vision-lab.git
cd ai-vision-lab
python -m http.server 8000 -d docs
# 打开 http://localhost:8000
```

页面会加载 `docs/assets/vestra.onnx`，内置 12 张测试样例，并支持拖拽上传。浅色背景的照片会自动反色，以贴近训练数据的深底亮衣分布。

![模型架构](docs/assets/architecture.png)

## 实验结果

测试集 10,000 张。传统基线使用原始或 PCA 降维后的像素；神经网络模型标注了测试时增强（TTA）。

| 模型 | 测试准确率 | Macro F1 | 参数量 | 训练耗时（CPU） |
| --- | --- | --- | --- | --- |
| 逻辑回归（PCA-50） | 0.8228 | 0.8218 | — | 183.6 s |
| 线性 SVM（PCA-50） | 0.8126 | 0.8081 | — | 27.2 s |
| 随机森林（200 棵） | 0.8762 | 0.8747 | — | 37.4 s |
| CNN（Keras） | 0.9194 | 0.9197 | 871,978 | 1,071.4 s |
| CNN 微调 + TTA | 0.9224 | 0.9219 | 871,978 | 372.4 s |
| SE-CNN v2 + TTA | 0.9069 | 0.9078 | 311,466 | 2,243.5 s |
| **集成 ft + v2（TTA）** | **0.9228** | **0.9225** | 1.18 M | — |

- 集成权重只在 6,000 张验证集上搜索，测试集不参与调参。
- 集成相比原始 CNN 提升 **+0.34 个百分点**，相比最强传统基线提升 **+4.66 个百分点**。
- 环境：Windows CPU（32 核），TensorFlow 2.22，batch size 128，Adam。

![模型对比](outputs/figures/model_comparison.png)

![训练曲线](outputs/figures/training_curves.png)

![集成权重搜索](outputs/figures/ensemble_weight_sweep.png)

## 误差分析

![混淆矩阵](outputs/figures/confusion_matrix_ensemble.png)

剩余错误集中在两类：

1. **上装之间互相混淆** —— 衬衫容易被判成 T 恤、套头衫或外套。28×28 下轮廓几乎一致，区分信号主要在领口、纽扣和衣长。
2. **鞋类边界模糊** —— 运动鞋、短靴、凉鞋之间存在少量互混，源于鞋帮高度与拍摄角度造成的轮廓重叠。

![每类 F1](outputs/figures/per_class_f1_ensemble.png)

![错例](outputs/figures/misclassified.png)

## 数据与划分

Fashion-MNIST：10 类 28×28 灰度服饰图，60,000 训练 / 10,000 测试，类别均衡。

| 类别 | 说明 | 类别 | 说明 |
| --- | --- | --- | --- |
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

从训练集按 9:1 随机切出验证集（固定种子），最终 **54,000 / 6,000 / 10,000**；像素归一化到 `[0, 1]`。

## 快速开始

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
python run_all.py            # 数据概览 + 基线 + 基础 CNN + 评估
python run_advanced.py       # 微调 + SE-CNN + 集成 + ONNX 导出
```

> **Windows 提示**：TensorFlow 安装包包含层级很深的头文件，虚拟环境路径超过 260 字符会报 `OSError: No such file or directory`；把环境建在短路径（如 `C:\tfenv`）即可规避。

分步执行（均在项目根目录）：

```bash
python -m src.eda
python -m src.baselines
python -m src.train --epochs 15
python -m src.finetune --epochs 4 --lr 2e-4
python -m src.train_v2 --epochs 18
python -m src.evaluate
python -m src.evaluate_v2
python -m tools.export_onnx
python -m src.predict --index 7
python -m src.predict --image photo.png
```

## 项目结构

```text
ai-vision-lab/
├── config.py                 # 路径、超参数、类别名、随机种子
├── run_all.py                # 基线 + 基础 CNN 流水线
├── run_advanced.py           # 微调 + SE-CNN + 集成 + ONNX
├── requirements.txt
├── src/
│   ├── data.py               # 加载、训练/验证切分、预处理
│   ├── eda.py                # 数据概览图
│   ├── models.py             # 基础 CNN（Keras Functional API）
│   ├── models_v2.py          # SE 注意力 CNN
│   ├── baselines.py          # 逻辑回归 / 线性 SVM / 随机森林
│   ├── train.py              # 基础 CNN 训练
│   ├── train_v2.py           # SE-CNN 训练（余弦调度、标签平滑）
│   ├── finetune.py           # 低学习率微调
│   ├── tta.py                # 测试时增强
│   ├── evaluate.py           # 基础评估与图表
│   ├── evaluate_v2.py        # 集成权重搜索与评估
│   ├── predict.py            # 单图推理
│   └── visualize.py          # 统一绘图风格
├── tools/
│   ├── export_onnx.py        # Keras → ONNX 并对拍校验
│   └── make_architecture.py  # 架构图
├── docs/                     # 静态浏览器演示（GitHub Pages）
│   ├── index.html
│   ├── app.js
│   ├── style.css
│   └── assets/               # vestra.onnx、样例图、架构图
└── outputs/                  # 图表、指标、预测数组、模型
```

## CNN 结构

```text
Input (28×28×1)
└─ 数据增强：旋转 0.06 / 缩放 0.10 / 平移 0.08 / 对比度 0.10
   ├─ Conv 3×3 ×32 → BN → ReLU → Conv ×32 → BN → ReLU → SE → MaxPool → Dropout 0.25
   ├─ Conv 3×3 ×64 → BN → ReLU → Conv ×64 → BN → ReLU → SE → MaxPool → Dropout 0.25
   ├─ Conv 3×3 ×128 → BN → ReLU → Conv ×128 → BN → ReLU → SE → MaxPool → Dropout 0.35
   ├─ GlobalAveragePooling → Dense 128 → Dropout 0.40
   └─ Dense 10 → Softmax
```

Vestra v2 在每个卷积阶段后加入 Squeeze-Excitation 通道注意力，使用余弦学习率调度与 0.05 标签平滑。浏览器演示运行的是微调后的基础 CNN（不含 TTA 时 92.10%）；README 主推的 92.28% 来自 TTA 集成。

## 可复现性说明

- NumPy 切分固定 `SEED=42`，权重初始化使用 `keras.utils.set_random_seed`。
- ONNX 导出带门槛：最大 |ONNX − Keras| 超过 `1e-4` 即失败；当前导出为 `5.5e-07`，预测一致率 100%。
- 训练耗时随 CPU 波动；受浮点归约顺序影响，多次运行的准确率可能相差千分之几。

## 后续计划

- 把集成蒸馏成单一更小的学生模型，进一步缩短浏览器推理时间。
- 在演示中加入 Grad-CAM 热力图，让用户看到模型关注哪些像素。
- 扩充迁移学习骨干与校准研究（ECE / 可靠性曲线）。
- 提供 TFLite 版本，支持移动端离线推理。

## 数据来源

Fashion-MNIST: Xiao, Rasul & Vollgraf, *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, 2017。数据通过 `tf.keras.datasets.fashion_mnist` 自动下载并缓存。