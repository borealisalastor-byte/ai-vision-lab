<h1 align="center">Vestra Studio</h1>

<p align="center">
  <strong>给照片标注 191 种日常物体，用摄像头持续跟踪，或者一次扫描整个文件夹——全部在浏览器里完成。</strong>
</p>

<p align="center">
  <a href="https://borealisalastor-byte.github.io/ai-vision-lab/"><img alt="在线演示" src="https://img.shields.io/badge/demo-浏览器直接打开-2F6BFF?style=flat-square"></a>
  <a href="#类别清单"><img alt="191 类" src="https://img.shields.io/badge/类别-191-12B76A?style=flat-square"></a>
  <a href="https://onnxruntime.ai/"><img alt="ONNX Runtime Web + WebAssembly" src="https://img.shields.io/badge/运行时-ONNX%20%2B%20WebAssembly-005CED?style=flat-square"></a>
  <a href="https://github.com/borealisalastor-byte/ai-vision-lab/stargazers"><img alt="GitHub Stars" src="https://img.shields.io/github/stars/borealisalastor-byte/ai-vision-lab?style=flat-square&amp;logo=github&amp;color=2F6BFF"></a>
  <a href="https://github.com/borealisalastor-byte/ai-vision-lab/forks"><img alt="GitHub Forks" src="https://img.shields.io/github/forks/borealisalastor-byte/ai-vision-lab?style=flat-square&amp;logo=github&amp;color=12B76A"></a>
  <a href="LICENSE"><img alt="许可：AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-blue?style=flat-square"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <strong>encoreshao 计算机视觉新仓库榜第 1 名</strong> · 2026 年 12 月 9–12 日<br>
  <sub><a href="https://github.com/encoreshao/github-trending/blob/a89c9cd6cd717954ecd4abaf97dd167210ec0fdd/index.js#L224-L229">独立榜单</a>按 Star 总数对近 7 天创建的仓库排名 ·
  <a href="https://github.com/encoreshao/github-trending/blob/a89c9cd6cd717954ecd4abaf97dd167210ec0fdd/docs/topics/computer-vision/2026/12/2026-12-09.csv">9 日</a> ·
  <a href="https://github.com/encoreshao/github-trending/blob/a89c9cd6cd717954ecd4abaf97dd167210ec0fdd/docs/topics/computer-vision/2026/12/2026-12-10.csv">10 日</a> ·
  <a href="https://github.com/encoreshao/github-trending/blob/a89c9cd6cd717954ecd4abaf97dd167210ec0fdd/docs/topics/computer-vision/2026/12/2026-12-11.csv">11 日</a> ·
  <a href="https://github.com/encoreshao/github-trending/blob/a89c9cd6cd717954ecd4abaf97dd167210ec0fdd/docs/topics/computer-vision/2026/12/2026-12-12.csv">12 日</a></sub>
</p>

<p align="center">
  <img src="outputs/tracking/tracking_demo.webp" alt="跟踪演示动画：Person、Bus、Jacket、Coat 与 Jeans 在街景中保持持久编号" width="640">
</p>

<p align="center"><sub>带持久编号的跟踪演示——合成平移片段的四秒循环，由 Python 流程在本地渲染。</sub></p>

---

## 概览

Vestra Studio 是一个本地优先的计算机视觉工作台：一套模型栈，三种浏览器工作流。给照片标注物体、用摄像头持续跟踪并保持编号，或者一次扫描整个文件夹并导出一份 CSV。检测、跟踪和导出都在浏览器里完成，任何一帧都不会离开设备。

仓库还包含构建和评估这套系统的 Python 工具：检测与跟踪命令行、COCO128 精确率/召回率实验、延迟基准测试，以及一个可选的概率场景推理研究模块。

| 能力 | 说明 |
| --- | --- |
| **类别** | 191 种日常物品，包括 `Person` |
| **模式** | 图片 · 实时摄像头 · 批量 |
| **运行时** | ONNX Runtime Web（WebAssembly）——不需要服务器往返 |
| **跟踪** | SORT 风格、按类别门控、持久编号 |
| **导出** | 单张与整批均支持 JSON / CSV |
| **许可** | AGPL-3.0 |

**快速跳转：** [快速开始](#快速开始) · [三种模式](#三种模式) · [工作原理](#工作原理) · [跟踪](#跟踪) · [精度与性能](#精度与性能) · [类别清单](#类别清单) · [项目结构](#项目结构) · [路线图](#路线图)

## 快速开始

### 在浏览器运行 Studio

**[打开在线演示](https://borealisalastor-byte.github.io/ai-vision-lab/)** —— 无需安装，模型按需加载。

也可以在本地启动静态前端：

```bash
python -m http.server 8000 -d docs
# http://localhost:8000
```

界面**默认英文**；底部的**中文**按钮会切换所有文案，包括物体名称和实时模式标签。页面内置八个示例场景、拖拽上传、置信度滑杆，以及 IndexedDB 上传历史（最近 24 张）。

### 运行 Python 工具

```bash
python -m pip install -r requirements.txt
python scripts/fetch_model.py              # 下载 omni191.onnx + coco.onnx，校验 SHA-256

python scripts/detect.py samples/bus.jpg   # 单图检测 -> outputs/detection/
python scripts/make_demo_clip.py           # 重新生成合成跟踪片段
python scripts/track_video.py              # 生成 tracked.mp4 + tracking.json + tracking_strip.png
python scripts/benchmark.py                # 生成 latency.csv/json + latency_breakdown.png
python tests/test_tracker.py               # 10 个跟踪器测试，不需要模型
```

依赖按用途拆分：

| 文件 | 用途 |
| --- | --- |
| `requirements.txt` | 检测、跟踪与命令行脚本 |
| `requirements-highacc.txt` | 可选的高精度 YOLO11m/x 流程 |
| `requirements-legacy.txt` | 旧的 Fashion-MNIST 分类器 |

## 三种模式

| 模式 | 作用 |
| --- | --- |
| **图片** | 拖入照片或选择示例。画布显示边框、标签与按类计数；分析面板拆分预处理、推理和解码耗时。`导出 JSON` / `导出 CSV` 写出结果。 |
| **实时摄像头** | 使用摄像头或内置演示片段。画面在 Web Worker 中分析，页面仍按屏幕刷新率绘制。每个目标都有持久编号、渐隐运动轨迹，并在两次检测之间平滑移动。 |
| **批量** | 一次加入多张照片，点 `开始扫描`，逐张检测并汇总：总物体数、不同类别数、总耗时和单图耗时。整批结果导出一份 CSV。 |

在图片页选择「细节增强」会重新检测当前照片。批量页切换模式后，再点一次「开始扫描」即可复查整批图片。[查看精度与耗时对比](#照片细节增强)

## 效果展示

这些静帧由混合检测器在置信度 0.25 下生成。[跟踪拼图](#跟踪) 展示了编号如何在巴士序列中保持稳定。

| 办公区 | 桌面 |
| :---: | :---: |
| ![办公区检测](outputs/detection/workspace_en.jpg) | ![桌面检测](outputs/detection/desk_en.jpg) |
| *置信度 0.25 下的混合检测* | *置信度 0.25 下的混合检测* |

![融合对比](outputs/detection/fusion_comparison.png)

*同一置信度阈值下的融合对比。图表比较仅使用世界模型（灰色）与 COCO 融合流程（蓝色）：合影里的人体框从 0 变为 18，每个场景的目标数都有增加。合影因隐私原因不公开，只展示计数。*

## 工作原理

![检测流水线](docs/assets/detection_pipeline.png)

1. **Letterbox** —— 保持比例缩放、填充并归一化，全部在画布里完成，没有服务器往返。
2. **两个检测器** —— 快速和细节增强使用 `YOLO11n`（11 MB），输出 COCO 与 Vestra 共有的 32 个类别。完整模式加载 `YOLO-World v2-S`（51 MB），覆盖全部 191 类。
3. **解码 + 按类别 NMS** —— 原始 `(1, C, A)` 张量变成框、分数与类别；重叠按类别抑制，杯子与碗可以共存。
4. **跟踪（实时模式）** —— 卡尔曼预测、匈牙利匹配、编号生命周期和运动轨迹。

三条执行路径共用同一套权重：图片模式跑在主线程，实时模式跑在 Worker，批量模式按队列顺序执行并显示每张图的进度。

## 跟踪

<p align="center">
  <img src="outputs/tracking/tracking_strip.png" alt="四帧跟踪拼图，展示街景中稳定的 Person 与 Bus 编号" width="780">
</p>

Python 侧跟踪器是 [`src/detection/tracker.py`](src/detection/tracker.py) 里的精简 SORT：

1. **匀速卡尔曼滤波**，状态为 `(cx, cy, w, h)` 及其速度，预测每条轨迹下一帧的位置。
2. **匈牙利匹配**（`scipy.optimize.linear_sum_assignment`）把预测与检测配对。
3. **按类别门控** —— `Cup` 的检测不会继承 `Bowl` 的轨迹，这消除了开放词表检测里最常见的换号来源。
4. **生命周期** —— 连续命中 `min_hits` 次才转为确认状态，连续 `max_age` 帧丢失后退休，因此单帧误检不会变成稳定编号。

在合成平移片段上运行（120 帧、24 fps、两个检测器）：

```text
demo_pan.mp4  120 frames @ 24 fps  stride 1
  unique tracks 17  mean lifetime 55.8 frames  detect 586.3 ms/frame
  #1   Person     frames 112  span   2-113 score 0.49
  #6   Bus        frames 110  span  10-119 score 0.93
  #9   Person     frames 108  span  13-119 score 0.57
```

`tracking.json` 记录每条轨迹的类别、帧区间、命中次数与分数，`tracking_strip.png` 就是上面的四帧拼图。顶部的循环动画是 `tracked.mp4` 的四秒截取，保存为 `tracking_demo.webp`。

浏览器侧在 [`docs/vcore.js`](docs/vcore.js) 里用了同一思路的轻量版：带速度预测的按类别 IoU 匹配，外加按编号的显示平滑，让边框在检测间隔里平滑移动，而不是按 1–3 Hz 一跳一跳。

## 精度与性能

下面的数字都由仓库内的脚本生成。

### 照片细节增强

默认的快速模式以 640 像素检测一次。细节增强用同一模型对水平翻转后的图片再做一次 960 像素检测。同类框的交并比（IoU）达到 50% 时进行一对一匹配，按置信度加权计算坐标。两个框的位置差异越大，最终分数越低。只在一次检测中出现的目标，另一次按零分计。滑块对合并后的分数设限，JSON 导出保留实际检测模式。实时跟踪仍然只检测一次。

| 模式 | IoU | 精确率 | 召回率 | 小目标召回率 | 漏检率 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 快速 | 50% | 77.75% | 47.00% | 31.17% | 53.00% | 58.59% |
| 细节增强 | 50% | 81.43% | 49.01% | 34.17% | 50.99% | 61.19% |
| 快速 | 75% | 60.59% | 36.63% | 21.03% | 63.37% | 45.66% |
| 细节增强 | 75% | 66.65% | 40.11% | 25.42% | 59.89% | 50.08% |

置信度阈值固定为 25%，预测框和标注框按类别一对一匹配。评测选取 COCO val2017 中的 512 张图片，每张至少包含两个属于映射类别、面积各占画面 1% 以内的目标。小目标召回率使用同一面积标准，其余指标统计这些图片中全部映射类别的目标。结果仅代表这组小目标较多的场景。

先排除开发阶段使用的四组图片（种子 2026–2029），再用种子 2030 和 2031 抽取两组互不重叠的图片。以图片为单位进行 10,000 次配对自助抽样。IoU 为 50% 时，精确率增幅的 95% 置信区间为 +2.63 至 +4.78 个百分点，召回率增幅为 +1.29 至 +2.74 个百分点。

表格中的离线评测使用 Pillow、NumPy、CPU 版 ONNX Runtime，并在 Node.js 中直接运行网页版的 JavaScript 解码器。另取每组的前 32 张图片，在 Chromium 中用批量页面和 WebAssembly 实测。IoU 为 50% 时，精确率从 78.99% 升至 83.17%，召回率从 46.71% 升至 51.05%。在测试设备上，快速模式整批耗时约 42 秒，细节增强约 124 秒。不同设备的耗时会有差异。

将完整的 [YOLO 标注](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip) 放到 COCO 根目录下的 `labels/val2017`，将命令列出的图片放到 `images/val2017`。

```bash
node --test tests/test_vcore.js
python scripts/evaluate_browser.py /path/to/coco --list-images
python scripts/evaluate_browser.py /path/to/coco
```

### 延迟

`scripts/benchmark.py` 把「单图耗时」掩盖的三段成本拆开：

| 配置 | 预处理 | 推理 | 解码 + NMS | 总计 | 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| COCO 80 · 320 px | 107 ms | 118 ms | 15 ms | **239 ms** | 4.2 fps |
| COCO 80 · 480 px | 72 ms | 222 ms | 13 ms | **307 ms** | 3.3 fps |
| COCO 80 · 640 px | 93 ms | 349 ms | 16 ms | **458 ms** | 2.2 fps |
| 191 类 · 480 px | 68 ms | 851 ms | 24 ms | **943 ms** | 1.1 fps |
| 混合端到端（480 + 640） | — | — | — | **1420 ms** | 0.7 fps |

![耗时分解](outputs/bench/latency_breakdown.png)

> **测量说明。** 这些数字来自开发本仓库的 Windows 笔记本，测量时有后台服务占着大约半个核。同一脚本在机器空闲时快 3–4 倍（COCO 320 为 34 ms，混合约 0.6 s）。因此绝对延迟取决于机器与负载，可复现的是耗时构成的比例；脚本会把运行环境写入 `latency.json`。

浏览器（WebAssembly、单线程）里，实时画面保持 **57 fps 的绘制**，检测频率约 **1.2 Hz（480 px，每次约 0.75 秒）**。这个差距就是为什么边框要在两次检测之间插值，而不是直接跳到结果。

### 高精度照片检测（可选）

可选的 Python 照片流程，返回原图坐标、Vestra 类别编号与置信分数，只覆盖 COCO 和 Vestra 共有的类别。它使用预训练 YOLO11x，输入为 640 像素方图，分数阈值为 37%。计算开销更高；浏览器和命令行默认模式不变。

```bash
python -m pip install -r requirements-highacc.txt
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt -o models/yolo11x.pt
python scripts/dual_detect.py samples/bus.jpg
```

| COCO128 小规模实验 | 精确率 | 召回率 | 漏检率 | F1 |
| --- | ---: | ---: | ---: | ---: |
| 开发集 | 88.35% | 55.15% | 44.85% | 67.91% |
| 测试集 | 93.22% | 74.83% | 25.17% | 83.02% |

在开发集比较 YOLO11m、YOLO11x 和两者融合，在精确率至少 88.30% 的配置中按 F1 选优。按同类、交并比至少 50% 一对一匹配。测试集已重复使用，可能与预训练数据重叠，不能保证在新照片上取得相同结果。

复现时先按下节运行 `real_precision.py`，再下载 YOLO11m 并执行：

```bash
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt -o models/yolo11m.pt
python scripts/dual_detect.py /path/to/coco128 --collect m
python scripts/dual_detect.py /path/to/coco128 --collect x
python scripts/dual_detect.py --select
```

结果写入 `outputs/real-pilot/dual.json`。

### Small Recovery 小目标补检（可选）

在需要优先降低漏检率时使用。保留 YOLO11x 原有结果，仅补充面积不超过图像 1% 且得到多路检测支持的框。额外推理增加耗时和内存占用。新增框的分数上限为 0.369，仅用于排序。

先按上节安装依赖并下载 YOLO11x 和 YOLO11m 权重，然后运行

```bash
python scripts/fetch_model.py
python scripts/small_recovery.py samples/bus.jpg
```

| YOLO11x → 补检（IoU ≥ 50%） | 精确率 | 召回率 | F1 |
| --- | ---: | ---: | ---: |
| COCO128 test | 93.22% → 93.50% | 74.83% → 78.23% | 83.02% → 85.19% |
| COCO128 fit | 90.00% → 87.96% | 64.54% → 66.93% | 75.17% → 76.02% |
| Penn-Fudan (行人) | 67.18% → 67.18% | 98.88% → 98.88% | 80.00% → 80.00% |

测试集已重复使用。fit 分组新增框的匹配率仅为 54.55%。Penn-Fudan 抽样中没有标注面积占比不超过 1% 的行人。结果不代表新场景下两项指标都能提升。浏览器和原命令的默认行为不变。

完成上节 COCO128 评估后，用以下命令复算结果。最后一行还需解压 [Penn-Fudan](https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip)，并会复用本地逐图缓存。

```bash
python scripts/cache_views.py /path/to/coco128
python scripts/small_recovery.py
python scripts/check_recovery.py --collect /path/to/coco128 /path/to/PennFudanPed
```

#### 严格补检与提前结束推理

执行 `python scripts/small_recovery.py samples/bus.jpg --strict`。严格模式要求 960 像素原图与翻转图均有同类框支持，交并比至少 50%。两个视角的分数都要达到 15%，面积小于图像 0.1% 时都要达到 25%。普通补检仍为默认选项。

两种模式都会检查是否存在可补检的候选框。若 YOLO11x 没有可支持补检的低分框，就跳过 YOLO11m。若两者没有共同支持的新框，就跳过辅助 ONNX 推理。在下方样本中，12.50% 的照片跳过了 YOLO11m，56.25% 跳过了辅助 ONNX 推理。这两个比例存在重叠，不能换算为耗时降幅。

| COCO val2017 小目标样本 · IoU ≥ 50% | 精确率 | 召回率 | 漏检率 | F1 |
| --- | ---: | ---: | ---: | ---: |
| YOLO11x | 85.63% | 65.32% | 34.68% | 74.11% |
| Small Recovery | 83.06% | 69.13% | 30.87% | 75.46% |
| Small Recovery `--strict` | 84.03% | 67.11% | 32.89% | 74.63% |

选项在评估前固定。严格模式比普通补检少误报，也少检出部分真目标。使用完整的 [YOLO 格式标注](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip)，按文件名排序，以种子 2026 抽取 48 张至少含两个面积占比不超过 1% 的映射目标的照片。评估这些照片中的全部映射目标。此结果不能代表完整 COCO 验证集。将标注放在 `labels/val2017`，所列原图放在 `images/val2017`。最后一个命令可从缓存复算。

```bash
python scripts/evaluate_recovery.py --list-images /path/to/coco
python scripts/evaluate_recovery.py --collect /path/to/coco
python scripts/evaluate_recovery.py
```

### 多尺度融合（可选）

运行 `python scripts/multiscale_recovery.py samples/bus.jpg`。需要上面的 YOLO11x 和 YOLO11m 权重。两者先在 640 像素下检测，YOLO11m 再以 1152 像素检测。融合时每个视角最多贡献一个同类框，匹配 IoU 至少为 55%。YOLO11x 和高分辨率 YOLO11m 分别占总分的 60% 和 40%，缺失项计零。普通分辨率的 YOLO11m 只帮助定位，避免重复计分。总分至少为 31% 才保留，随后对同类框去重。此模式可能移动或移除原框，每张图均需运行高分辨率推理。默认模式保持不变。

| COCO val2017 留出样本 | 精确率 | 召回率 | 漏检率 | F1 |
| --- | ---: | ---: | ---: | ---: |
| Small Recovery · IoU ≥ 50% | 77.30% | 61.64% | 38.36% | 68.59% |
| 多尺度融合 · IoU ≥ 50% | 79.38% | 63.04% | 36.96% | 70.27% |
| Small Recovery · IoU ≥ 75% | 66.49% | 53.02% | 46.98% | 58.99% |
| 多尺度融合 · IoU ≥ 75% | 68.66% | 54.53% | 45.47% | 60.78% |

在 50% IoU 下，按图片配对重采样所得的 95% 差值区间为精确率 +0.17 至 +4.01 个百分点，召回率 +0.11 至 +2.72 个百分点。在这组样本上，两个区间均高于零。

在种子 2026 和 2027 的样本上调整参数后，固定规则，从其余符合上文条件的图片中以种子 2028 抽取 96 张。两个方法在相同图片上重新推理，对所有映射类别按分数降序做同类一对一匹配。结果仅适用于这批小目标较多的照片。复测需要上文的 COCO 文件和原版 ONNX 权重，最后一条命令只需缓存和 NumPy。

```bash
python scripts/evaluate_recovery.py --holdout --list-images /path/to/coco
python scripts/evaluate_recovery.py --holdout --collect /path/to/coco
python scripts/evaluate_recovery.py --holdout
```

#### YOLO11x 高分辨率复检（可选）

使用 `--x960` 时，程序会复用已经加载的 YOLO11x 权重，在 960 像素下再推理一次。这会增加每张图片的计算量。该模式同时调整了融合权重和阈值，因此下表衡量的是整套配置的效果。省略该选项可保持原来的多尺度检测结果。

| COCO val2017 · 独立样本 | 精确率 | 召回率 | 漏检率 | F1 |
| --- | ---: | ---: | ---: | ---: |
| 多尺度融合 · IoU ≥ 50% | 79.12% | 62.59% | 37.41% | 69.89% |
| 多尺度融合 + `--x960` · IoU ≥ 50% | 80.10% | 63.75% | 36.25% | 71.00% |
| 多尺度融合 · IoU ≥ 75% | 69.29% | 54.81% | 45.19% | 61.20% |
| 多尺度融合 + `--x960` · IoU ≥ 75% | 68.74% | 54.71% | 45.29% | 60.93% |

两种方法使用同一批照片。上节的样本用于本轮调参。固定配置后，从剩余符合条件的图片中用随机种子 2029 抽取 96 张，排除前三次抽样的所有照片。评估覆盖所有映射类别，不能直接用本表的绝对数值与上表比较。

在 50% IoU 下，占画面面积不超过 1% 的目标召回率从 49.38% 提高到 51.25%。在更严格的 75% IoU 下，精确率和召回率均略有下降，因此高分辨率复检默认关闭。

在 50% IoU 下，按图片配对重采样得到的 95% 变化区间为精确率 -0.18 至 +2.13 个百分点、召回率 +0.31 至 +2.03 个百分点。区间包含零的指标仍有不确定性。

```bash
python scripts/multiscale_recovery.py samples/bus.jpg --x960
python scripts/evaluate_recovery.py --x960 --list-images /path/to/coco
python scripts/evaluate_recovery.py --x960 --collect /path/to/coco
python scripts/evaluate_recovery.py --x960
```

### 减少照片漏检（可选）

这个可选 Python 模式把标注图和检测框 JSON 保存到 `outputs/recall/`，浏览器版保持原样。

```bash
python -m pip install -r requirements.txt
python scripts/fetch_model.py
python scripts/recall.py samples/bus.jpg
```

默认保留 `consensus`。优先减少漏检时，运行 `python scripts/recall.py --profile extended samples/bus.jpg`。在这个小规模实验里，漏检率相对 `consensus` 下降 **12.50%**，精确率下降 **4.04 个百分点**。推理时间有限时可以用 `recall_first`。

| COCO128 小规模实验 | 精确率 | 召回率 | 漏检率 | F1 |
| --- | ---: | ---: | ---: | ---: |
| 原始 | 86.96% | 54.42% | 45.58% | 66.95% |
| 严格 | 95.89% | 47.62% | 52.38% | 63.64% |
| 原图与翻转图 | 90.70% | 53.06% | 46.94% | 66.95% |
| `consensus` | 88.30% | 56.46% | 43.54% | 68.88% |
| `recall_first` | 86.14% | 59.18% | 40.82% | 70.16% |
| `verified` | 86.00% | 58.50% | 41.50% | 69.64% |
| `extended` | 84.26% | 61.90% | 38.10% | 71.37% |

- `consensus` 结合原图、翻转图和高分辨率原图。分数达到 0.50 直接保留；否则需要至少两个视角的同类框分数达到 0.225、交并比达到 0.50。
- `recall_first` 把这两个下限降到 0.20 和交并比 0.45。
- `verified` 和 `extended` 增加高分辨率翻转图。分数低于 0.45 时需要三个视角支持，交并比至少 0.45，分数下限分别为 0.20 和 0.15。
- 未映射类别仍使用原图的 25% 阈值。

按同类、交并比至少 50% 一对一匹配；漏检率 = 100% − 召回率。参数在开发集上选择，原测试集被复用做探索性比较。COCO train2017 可能与检测器训练数据重叠；在独立照片上验证之前，不要把这些结果当作泛化结论。此前的 MRF 实验没有显示明确的平均精度增益，所以这些模式使用原始分数。

解压 [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) 后运行：

```bash
python scripts/real_precision.py /path/to/coco128
python scripts/recall.py --pilot /path/to/coco128
```

生成 `outputs/recall/comparison.json`。

## 类别清单

共 191 类：你列出的 190 项（厨房与餐具、家电、家具、卧室、卫浴、衣物、鞋履、包袋、电子设备、办公、清洁、工具、园艺、交通、食品、文娱）再加上 `Person`，这样有人的照片也能画出人体框。

| 分组 | 示例 | 数量 |
| --- | --- | ---: |
| 厨房与餐具 | 盘子、碗、马克杯、砧板、平底锅 | 20 |
| 家电与工具 | 冰箱、搅拌机、电水壶、开罐器 | 10 |
| 客厅与家具 | 沙发、书架、窗帘、台灯 | 10 |
| 卧室与睡眠 | 床垫、枕头、羽绒被、床头柜 | 10 |
| 卫浴与个护 | 牙刷、洗发水、剃须刀、吹风机 | 20 |
| 衣物 | T恤、毛衣、牛仔裤、连衣裙 | 10 |
| 鞋与配饰 | 运动鞋、靴子、腰带、手套 | 10 |
| 包与随身 | 钱包、钥匙、背包、太阳镜 | 10 |
| 电子设备 | 手机、显示器、头戴耳机、充电器 | 10 |
| 家居小件 | 路由器、音箱、相机、手电筒 | 10 |
| 办公与学习 | 钢笔、荧光笔、订书机、信封 | 20 |
| 清洁与洗衣 | 拖把、吸尘器、洗衣液、垃圾桶 | 10 |
| 工具与五金 | 锤子、扳手、卷尺、灯泡 | 10 |
| 户外与园艺 | 铲子、割草机、烤架、花盆 | 10 |
| 交通与出行 | 汽车、自行车、头盔、护照 | 10 |
| 食品与饮料 | 面包、大米、鸡蛋、牛奶、水瓶 | 10 |
| 文娱与运动 | 书、桌游、吉他、瑜伽垫 | 10 |
| 额外 | 人 | 1 |

## 项目结构

```text
ai-vision-lab/
├── docs/                    # Vestra Studio（GitHub Pages）
│   ├── index.html, style.css
│   ├── app.js               # 图片 / 实时 / 批量界面、双语、分析、导出
│   ├── vcore.js             # 解码、NMS、跟踪器（与 Worker 共用）
│   ├── worker.js            # ONNX Runtime Web 推理，脱离主线程
│   └── assets/              # 模型、标签、示例图、演示片段
├── src/
│   ├── detection/           # Python 检测、融合、跟踪与标签
│   │   ├── detector.py
│   │   ├── hybrid.py
│   │   ├── preprocess.py
│   │   ├── postprocess.py
│   │   ├── tracker.py
│   │   ├── video.py
│   │   ├── labels.py
│   │   └── coco_map.py
│   └── ...                  # 旧的 Fashion-MNIST 模块
├── scripts/                 # 命令行、基准测试与实验
│   ├── detect.py
│   ├── track_video.py
│   ├── benchmark.py
│   ├── dual_detect.py       # 高精度 YOLO11m/x 流程
│   ├── recall.py            # 多视角召回配置
│   ├── real_precision.py
│   ├── scene_experiment.py
│   ├── fetch_model.py
│   └── make_demo_clip.py
├── tests/                   # 跟踪器 + 场景推理测试
├── research/                # 概率场景推理说明
├── tools/                   # ONNX 导出与示意图生成
├── outputs/                 # 图表、JSON、视频与基准测试产物
├── samples/                 # 照片、合成片段与致谢
├── requirements.txt         # 检测、跟踪与命令行
├── requirements-highacc.txt # 可选的 YOLO11m/x 流程
├── requirements-legacy.txt  # 旧的 Fashion-MNIST 分类器
├── config.py                # 旧分类器配置
├── run_all.py               # 旧 Fashion-MNIST 流程
└── run_advanced.py          # 旧分类器实验
```

## 研究：概率场景推理

可选 Python 研究模块在现有检测结果之上加入单调置信度校准、从标注数据学习的二元成对马尔可夫随机场（MRF）、带阻尼的置信传播、分布偏移压力测试，以及独立的二状态贝叶斯存在性滤波器。它不修改原始检测器或浏览器行为；暂不提供训练好的场景模型，也不宣称真实图像准确率已经提升。

- [方法、标注格式、消融实验与复现命令](research/scene_reasoning.md)
- 运行无需模型权重的测试：`python tests/test_scene_reasoning.py`

## 局限

| 局限 | 影响 |
| --- | --- |
| **零样本，未微调** | 开放词表检测在相似类别（`Cup`/`Mug`/`Glass`、`Sofa`/`Armchair`）和很小的物体上弱于有监督检测器。 |
| **标签页里同时只驻留一个模型** | 页面常驻 11 MB 的 COCO 模型，只有选择 191 类时才加载 51 MB 的模型，因为低内存标签页扛不住两个。 |
| **WebAssembly 单线程** | GitHub Pages 无法使用 `SharedArrayBuffer`，浏览器路径比 Python 路径慢数倍。 |
| **跟踪只依赖 IoU 与运动** | 同类物体高速交叉时可能换号，没有外观特征或重识别。 |
| **没有分割，也没有按类阈值** | 实时模式只有一个全局置信度阈值。 |

## 路线图

- [ ] 在小型精选数据集（厨房、桌面、衣柜）上微调开放词表检测器。
- [ ] 把 191 类模型蒸馏成更轻的学生模型，争取浏览器端亚秒级推理。
- [ ] 增加按类别阈值与「隐藏低置信度」开关。
- [ ] 给跟踪器加外观嵌入，处理同类交叉与更长遮挡。
- [ ] 导出 TFLite 版本，支持移动端离线使用。

## 模型与致谢

- **检测器** —— YOLO-World v2-S（开放词表，内置 191 个文本提示）与 YOLO11n（COCO），由 Ultralytics 导出。权重为 **AGPL-3.0**，因此本仓库整体也是 AGPL-3.0——见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- **ONNX 模型文件** —— 两个文件都从本仓库 Release `v2.0.0` 下载，并按固定的 SHA-256 校验。
- **示例照片** —— `bus.jpg` / `zidane.jpg` 来自 Ultralytics 演示素材，另外八张来自 Unsplash，署名见 [`samples/credits.json`](samples/credits.json)。
- **演示片段** —— `samples/demo_pan.mp4` 是合成的：由 `scripts/make_demo_clip.py` 在这两张照片上滑动窗口生成。

<p align="center"><sub>Vestra Studio · 浏览器里的本地优先视觉工具</sub></p>

<details>
<summary><strong>v3 改了什么</strong></summary>

| 之前（v2） | 现在（v3 Studio） |
| --- | --- |
| 一次只能处理一张图 | 同一页面里的**图片 · 实时摄像头 · 批量**三种模式 |
| 静态边框 | 实时模式下有**稳定跟踪编号**、运动轨迹与卡尔曼预测 |
| 两个模型都在主线程按需加载 | 检测放进 **Web Worker**，实时画面仍以 60 fps 绘制 |
| 只有「单图耗时」 | **耗时分解**（预处理 / 推理 / 解码）、类别直方图、置信度分布 |
| 结果拿不走 | 单张与整批都支持 **JSON / CSV 导出** |
| Python 脚本只能检测 | **SORT 跟踪器**、视频跟踪脚本、基准测试脚本与单元测试 |
| 默认 32 线程的 ONNX 会话 | 限制会话线程数，两个模型不再互相抢核 |

</details>

<details>
<summary><strong>旧的 Fashion-MNIST 分类器</strong></summary>

这个仓库最早是一个 Fashion-MNIST 服饰分类器。那些模块仍保留在 `src/` 里作参考，依赖保存在 `requirements-legacy.txt`。当前活跃的项目是 191 类检测 Studio。

</details>
