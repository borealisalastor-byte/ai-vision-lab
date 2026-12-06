# Vestra：服饰图像分类基准

[English](README.md) | **简体中文**

一个基于 **Fashion-MNIST** 数据集、可直接运行的深度学习入门项目：在同一个数据划分、同一套评估口径下，对比**逻辑回归、线性 SVM、随机森林** 与**卷积神经网络（CNN）** 的图像分类表现，并产出可复现的训练曲线、混淆矩阵、错例分析与推理示例。

技术栈：Python · TensorFlow / Keras · scikit-learn · Matplotlib

---

## 项目亮点

- **完整对比实验**：3 个传统机器学习基线 + 1 个自建 CNN，统一使用 54,000 张训练图、6,000 张验证图、10,000 张测试图。
- **一条命令复现**：`python run_all.py` 依次完成数据概览、基线训练、CNN 训练、评估与出图。
- **工程化组织**：配置集中管理、固定随机种子、训练回调（最优权重保存 / 早停 / 学习率衰减 / 日志）。
- **实验产物齐全**：模型文件、指标 JSON、分类报告、混淆矩阵、每类 F1、错例网格、对比柱状图。
- **可解释性分析**：不只报一个准确率，还定位了「衬衫 / T 恤 / 外套」等易混类别的具体混淆方向。

## 任务与数据

Fashion-MNIST 是 10 类服饰灰度图数据集，每张 28×28：

| 类别 | 说明 | 类别 | 说明 |
| --- | --- | --- | --- |
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

- 原始划分：60,000 张训练 / 10,000 张测试，类别完全均衡。
- 本项目从训练集按 9:1 随机切出验证集（固定种子，类别均衡），最终 **54,000 / 6,000 / 10,000**。
- 像素归一化到 `[0, 1]`；CNN 输入形状 `(28, 28, 1)`，传统模型使用展平后的 784 维向量。

## 项目结构

```text
ai-vision-lab/
├── config.py              # 路径、超参数、类别名、随机种子
├── run_all.py             # 端到端流水线
├── requirements.txt
├── src/
│   ├── data.py            # 数据加载、训练/验证切分、预处理
│   ├── eda.py             # 样本网格与类别分布图
│   ├── models.py          # CNN 结构（Keras Functional API）
│   ├── baselines.py       # 逻辑回归 / 线性 SVM / 随机森林
│   ├── train.py           # CNN 训练、回调、模型与历史保存
│   ├── evaluate.py        # 测试集评估、对比表与全部图表
│   ├── predict.py         # 测试样本或外部图片推理
│   └── visualize.py       # 统一的绘图风格与图表函数
├── data/                  # 数据缓存目录（Keras 自动下载）
└── outputs/
    ├── figures/           # 9 张结果图
    ├── metrics/           # metrics.json、history、预测数组、对比表
    └── models/            # cnn_fashion_mnist.keras
```

## 快速开始

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
python run_all.py
```

> **Windows 提示**：TensorFlow 安装包包含层级很深的头文件，若虚拟环境路径过长（超过 260 字符）会报 `OSError: No such file or directory`。把虚拟环境建在短路径（例如 `C:\tfenv`）即可规避；本项目即在 `C:\tfenv` 中完成训练与验证。

单步执行（均在项目根目录）：

```bash
python -m src.eda                    # 数据概览图
python -m src.baselines              # 三个传统模型
python -m src.train --epochs 15      # CNN 训练
python -m src.evaluate               # 评估与对比图表
python -m src.predict --index 7      # 预测测试集第 7 张
python -m src.predict --image foo.png  # 预测外部 28x28 灰度图
```

## 实验结果

测试集 10,000 张，统一口径（accuracy / macro-F1）：

| 模型 | Test accuracy | Macro F1 | 训练耗时（CPU） |
| --- | --- | --- | --- |
| Logistic Regression（PCA-50） | 0.8228 | 0.8218 | 183.6 s |
| Linear SVM（PCA-50） | 0.8126 | 0.8081 | 27.2 s |
| Random Forest（200 棵） | 0.8762 | 0.8747 | 37.4 s |
| **CNN（871,978 参数）** | **0.9194** | **0.9197** | 1,071.4 s |

- CNN 相比最强传统基线（随机森林）提升 **+4.32 个百分点**，macro-F1 提升 **+4.50**。
- 训练环境：Windows CPU（32 核），TensorFlow 2.22，batch size 128，Adam 1e-3，15 个 epoch，早停 patience=4。
- `outputs/metrics/metrics.json` 保存了逐类 precision / recall / F1 与完整混淆矩阵；`results_table.md` 为可引用的 Markdown 表格。

![模型对比](outputs/figures/model_comparison.png)

![训练曲线](outputs/figures/training_curves.png)

## 误差分析

![混淆矩阵](outputs/figures/confusion_matrix.png)

从混淆矩阵可以看到两类典型错误：

1. **上装内部混淆**：Shirt 与 T-shirt/top、Pullover、Coat 互相错分（Shirt 的召回率最低）。这些类别在 28×28 分辨率下轮廓高度相似，主要差异在领口、纽扣、衣长等细节。
2. **鞋类边界混淆**：Sneaker 与 Ankle boot、Sandal 之间存在少量互混，原因与鞋帮高度、拍摄角度造成的轮廓重叠有关。

![每类 F1](outputs/figures/per_class_f1.png)

![错例](outputs/figures/misclassified.png)

这些错例说明当前模型的主要瓶颈不是容量不足，而是**细粒度判别信息在低分辨率下丢失**；后续可通过更强数据增强、注意力模块或迁移学习进一步改善。

## 方法说明

### 传统机器学习基线

| 模型 | 处理流程 | 设计考虑 |
| --- | --- | --- |
| Logistic Regression | StandardScaler → PCA(50) → 多项逻辑回归 | 线性决策面基线，PCA 降低维度与共线性 |
| Linear SVM | StandardScaler → PCA(50) → LinearSVC(C=0.1) | 最大间隔线性分类器，训练快、可解释 |
| Random Forest | 原始 784 维像素 → 200 棵决策树 | 非线性树模型基线，无需特征工程 |

### CNN 结构

```text
Input (28×28×1)
└─ 数据增强：RandomRotation(0.05) / RandomZoom(0.08) / RandomTranslation(0.05)
   ├─ Conv 3×3 ×32 → BN → ReLU → Conv 3×3 ×32 → BN → ReLU → MaxPool → Dropout 0.25
   ├─ Conv 3×3 ×64 → BN → ReLU → Conv 3×3 ×64 → BN → ReLU → MaxPool → Dropout 0.30
   ├─ Flatten → Dense 256 → BN → ReLU → Dropout 0.50
   └─ Dense 10 → Softmax
```

训练策略：

- 损失函数 `sparse_categorical_crossentropy`，优化器 Adam，初始学习率 `1e-3`。
- `ModelCheckpoint` 按 `val_accuracy` 保存最优权重；`EarlyStopping`（patience=4）恢复最优权重；`ReduceLROnPlateau`（patience=2，factor=0.5）自动降学习率。
- 数据增强层内置于模型中，推理阶段自动关闭，导出的 `.keras` 可直接用于预测。

### 评估口径

- 主指标：test accuracy 与 macro-F1（类别均衡，macro 与 weighted 接近）。
- 辅助：逐类分类报告、原始/归一化混淆矩阵、错例可视化。
- 所有随机过程固定 `SEED=42`（NumPy 切分 + `keras.utils.set_random_seed`），但由于 CPU 浮点归约顺序差异，多次运行的小数位可能略有浮动。

## 可扩展方向

- 使用迁移学习（如在更大数据集上预训练的小型骨干）或知识蒸馏提升上装类别的细粒度区分。
- 引入 Test-Time Augmentation、Label Smoothing、Cosine 学习率衰减。
- 对 Shirt/T-shirt/Pullover/Coat 混淆簇做专项特征（边缘、领口）或损失加权。
- 导出 TFLite / ONNX，配合 Grad-CAM 做可视化解释与端侧部署。

## 数据来源

Fashion-MNIST: Xiao, Rasul & Vollgraf, *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*, 2017。数据通过 `tf.keras.datasets.fashion_mnist` 自动下载并缓存。