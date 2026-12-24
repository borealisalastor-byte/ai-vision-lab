# Vestra Studio · 在浏览器里检测、跟踪并批量扫描 191 种日常物品

[English](README.md) | **简体中文**

[![在线演示](https://img.shields.io/badge/demo-浏览器直接打开-2F6BFF?style=flat-square)](https://borealisalastor-byte.github.io/ai-vision-lab/)
[![类别](https://img.shields.io/badge/日常类别-191-12B76A?style=flat-square)](#类别清单)
[![模式](https://img.shields.io/badge/模式-图片%20%C2%B7%20实时%20%C2%B7%20批量-8B5CF6?style=flat-square)](#三种模式)
[![运行时](https://img.shields.io/badge/运行时-ONNX%20%2B%20WebAssembly-005CED?style=flat-square)](https://onnxruntime.ai/)
[![许可](https://img.shields.io/badge/license-AGPL--3.0-blue?style=flat-square)](LICENSE)

同一套本地模型，三种用法：给照片标注物体、用摄像头持续跟踪并保持编号、或一次扫描整批照片并导出
一份 CSV。检测、跟踪和导出都在浏览器里完成——任何一帧都不会离开设备。

**在线演示：** https://borealisalastor-byte.github.io/ai-vision-lab/

> 这个仓库最早是一个 Fashion-MNIST 服饰分类器。那些模块仍保留在 `src/` 里作参考，
> 现在项目的主体是 191 类检测、多目标跟踪与 `docs/` 里的 Studio 前端。分类器依赖保存在
> `requirements-legacy.txt`。

---

## 高精度照片检测（可选）

此 Python 命令仅检测 COCO 和 Vestra 共有的类别，输出原图坐标、Vestra 类别编号和置信分数。它使用预训练 YOLO11x，输入为 640 像素方图，分数阈值为 37%。计算开销更高，浏览器版和现有默认模式不变。安装可选依赖后，在仓库根目录运行以下命令。

```bash
python -m pip install -r requirements-highacc.txt
mkdir -p models
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11x.pt -o models/yolo11x.pt
python scripts/dual_detect.py samples/bus.jpg
```

| COCO128 | 精确率 | 召回率 | 漏检率 | F1 |
| --- | ---: | ---: | ---: | ---: |
| 开发集 | 88.35% | 55.15% | 44.85% | 67.91% |
| 测试集 | 93.22% | 74.83% | 25.17% | 83.02% |

在开发集比较 YOLO11m、YOLO11x 和两者融合，在精确率至少 88.30% 的配置中按 F1 选优。按同类且交并比至少 50% 一对一匹配。测试集已重复使用，可能与预训练数据重叠，不能保证在新照片上取得相同结果。先按下节运行 real_precision.py，再执行以下命令复现，结果保存在 `outputs/real-pilot/dual.json`.

```bash
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt -o models/yolo11m.pt
python scripts/dual_detect.py /path/to/coco128 --collect m
python scripts/dual_detect.py /path/to/coco128 --collect x
python scripts/dual_detect.py --select
```

## 减少照片漏检

在仓库根目录运行以下命令。这个可选 Python 模式把标注图和检测框 JSON 保存到
`outputs/recall/`，浏览器版保持原样。

```bash
python -m pip install -r requirements.txt
python scripts/fetch_model.py
python scripts/recall.py samples/bus.jpg
```

默认保留 `consensus`。优先减少漏检时，运行 `python scripts/recall.py --profile extended samples/bus.jpg`。
与默认模式相比，测试集漏检率相对下降 **12.50%**，精确率下降 **4.04 个百分点**。
如果推理时间有限，`recall_first` 可沿用原来的推理次数。

| COCO128 | 精确率 | 召回率 | 漏检率 | F1 |
| --- | ---: | ---: | ---: | ---: |
| 原始 | 86.96% | 54.42% | 45.58% | 66.95% |
| 严格 | 95.89% | 47.62% | 52.38% | 63.64% |
| 原图与翻转图 | 90.70% | 53.06% | 46.94% | 66.95% |
| `consensus` | 88.30% | 56.46% | 43.54% | 68.88% |
| `recall_first` | 86.14% | 59.18% | 40.82% | 70.16% |
| `verified` | 86.00% | 58.50% | 41.50% | 69.64% |
| `extended` | 84.26% | 61.90% | 38.10% | 71.37% |

原始和严格模式的分数阈值分别为 25% 和 40%。默认模式结合原图、翻转图和高分辨率原图，
分数达到 50% 可直接保留，否则需至少两个视角的同类框分数达到 22.5%，交并比达到 50%。
`recall_first` 把后两个阈值降到 20% 和 45%。
`verified` 和 `extended` 增加高分辨率翻转图，耗时更长。分数低于 45% 时需至少三个视角支持，
交并比至少为 45%，各视角分数下限分别为 20% 和 15%。未映射类别仍使用原图的 25% 阈值。

仅评估 COCO 映射类别。按同类、交并比至少 50% 一对一匹配，漏检率等于 100% 减召回率。
在开发集上选参数，复用原测试集做探索性比较。COCO train2017 可能与模型训练数据重叠，
结果仍需在独立照片上验证。此前 MRF 未显示明确的平均精度增益，这里使用原始分数。

解压 [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip)
后依次运行以下命令，即可生成 `outputs/recall/comparison.json`。

```bash
python scripts/real_precision.py /path/to/coco128
python scripts/recall.py --pilot /path/to/coco128
```

## v3 改了什么

| 之前（v2） | 现在（v3 Studio） |
| --- | --- |
| 一次只能处理一张图 | 同一页面里的 **图片 · 实时摄像头 · 批量** 三种模式 |
| 静态边框 | 实时模式下有**稳定跟踪编号**、运动轨迹与卡尔曼预测 |
| 两个模型都在主线程按需加载 | 检测放进 **Web Worker**，实时画面仍以 60 fps 绘制 |
| 只有「单图耗时」 | **耗时分解**（预处理 / 推理 / 解码）、类别直方图、置信度分布 |
| 结果拿不走 | 单张与整批都支持 **JSON / CSV 导出** |
| Python 脚本只能检测 | **SORT 跟踪器**、视频跟踪脚本、基准测试脚本与单元测试 |
| 默认 32 线程的 ONNX 会话 | 限制会话线程数，两个模型不再互相抢核 |

## 三种模式

**图片** —— 拖入照片或点选示例，画布上直接出现边框、标签与按类计数，分析面板显示这次推理的时间
花在哪里；`导出 JSON` / `导出 CSV` 可以把结果写出来。

**实时摄像头** —— 打开摄像头，或直接用内置演示片段（没有摄像头时也能看）。画面在本机画布里读取，
送进 Worker 分析，页面与此同时仍按屏幕刷新率绘制。每个目标都有编号（如 `#12 Person 0.91`）、
渐隐的运动轨迹，并在短暂漏检时保持编号。HUD 会把画面帧率、检测频率和输入分辨率分开显示——它们
本来就不是一个数字。

**批量** —— 一次拖入多张照片，点 `开始扫描`，逐张排队、检测、汇总：总物体数、不同类别数、总耗时、
单图平均耗时；整批结果可以导出一份 CSV。

## 本地运行

```bash
pip install -r requirements.txt
python scripts/fetch_model.py            # 下载 omni191.onnx + coco.onnx，校验 SHA-256

python scripts/detect.py samples/bus.jpg # 单图检测 -> outputs/detection/
python tests/test_tracker.py             # 10 个跟踪器测试，不需要模型
python scripts/make_demo_clip.py         # 生成 samples/demo_pan.mp4（合成平移片段）
python scripts/track_video.py            # 生成 tracked.mp4、tracking.json 与拼图
python scripts/benchmark.py              # 生成 latency.csv/json 与 latency_breakdown.png
```

`requirements.txt` 覆盖检测、跟踪与命令行脚本；可选的 Fashion-MNIST 分类器使用
`requirements-legacy.txt`，高精度 YOLO11m/x 流程使用 `requirements-highacc.txt`。

浏览器演示：

```bash
python -m http.server 8000 -d docs
# 打开 http://localhost:8000
```

页面**默认英文**，底部的 **中文** 按钮会切换所有文案，包括物体名称与实时模式的标签。页面内置
八个示例场景，支持拖拽上传、置信度滑杆，以及上传记录（`IndexedDB`，最近 24 张，可回看、删除、
清空）。

## 跟踪

![跟踪拼图](outputs/tracking/tracking_strip.jpg)

Python 侧的跟踪器是 [`src/detection/tracker.py`](src/detection/tracker.py) 里的精简 SORT：

1. **匀速卡尔曼滤波**，状态为 `(cx, cy, w, h)` 及其速度，预测每条轨迹下一帧的位置。
2. **匈牙利匹配**（`scipy.optimize.linear_sum_assignment`）把预测与检测配对。
3. **按类别门控**：`Cup` 的检测不会继承 `Bowl` 的轨迹，这消除了开放词表检测里最常见的换号来源。
4. **生命周期**：连续命中 `min_hits` 次才转为确认状态，连续 `max_age` 帧丢失后退休，因此单帧误检
   不会变成稳定编号。

在合成平移片段上运行（120 帧、24 fps、两个检测器）：

```text
demo_pan.mp4  120 frames @ 24 fps  stride 1
  unique tracks 17  mean lifetime 55.8 frames  detect 586.3 ms/frame
  #1   Person     frames 112  span   2-113 score 0.49
  #6   Bus        frames 110  span  10-119 score 0.93
  #9   Person     frames 108  span  13-119 score 0.57
```

`tracking.json` 记录每条轨迹的类别、帧区间、命中次数与分数，`tracking_strip.jpg` 就是上面的
四帧拼图。

浏览器侧在 [`docs/vcore.js`](docs/vcore.js) 里用了同一思路的轻量版：带速度预测的按类别 IoU 匹配，
外加按编号的显示平滑，让边框在检测间隔里平滑移动，而不是按 1–3 Hz 一跳一跳。

## 实测性能

`scripts/benchmark.py` 把「单图耗时」掩盖的三段成本拆开：

| 配置 | 预处理 | 推理 | 解码 + NMS | 总计 | 吞吐 |
| --- | --- | --- | --- | --- | --- |
| COCO 80 · 320 px | 107 ms | 118 ms | 15 ms | **239 ms** | 4.2 fps |
| COCO 80 · 480 px | 72 ms | 222 ms | 13 ms | **307 ms** | 3.3 fps |
| COCO 80 · 640 px | 93 ms | 349 ms | 16 ms | **458 ms** | 2.2 fps |
| 191 类 · 480 px | 68 ms | 851 ms | 24 ms | **943 ms** | 1.1 fps |
| 混合端到端（480 + 640） | — | — | — | **1420 ms** | 0.7 fps |

![耗时分解](outputs/bench/latency_breakdown.png)

这些数字来自开发本仓库的 Windows 笔记本，**测量时有后台服务占着大约半个核**；同一脚本在机器空闲时
测得的数字快 3–4 倍（COCO 320 为 34 ms，混合约 0.6 s）。因此绝对延迟取决于机器与负载，可复现的是
耗时构成的比例；脚本会把运行环境写进 `latency.json`。

浏览器（WebAssembly、单线程）里，实时画面能保持 **57 fps 的绘制**，检测频率约 **1.2 Hz（480 px，
每次约 0.75 秒）**——这也是为什么边框要在两次检测之间做插值，而不是直接跳到结果。

## 工作原理

![流水线](docs/assets/detection_pipeline.png)

1. **Letterbox** —— 保持比例缩放、填充并归一化，全部在画布里完成，没有服务器往返。
2. **两个检测器** —— `YOLO11n` COCO 模型（11 MB）负责人与常见物体，`YOLO-World v2-S` 开放词表模型
   （51 MB）覆盖 191 类清单；COCO 的人体框会与世界模型的输出融合。
3. **解码 + 按类别 NMS** —— 原始 `(1, C, A)` 张量变成框、分数与类别，重叠按类别抑制，杯子与碗可以
   共存。
4. **跟踪**（实时模式）—— 卡尔曼预测、匈牙利匹配、编号生命周期、运动轨迹。

页面里三条执行路径共用同一套权重：图片模式跑在主线程，实时模式跑在 Worker，批量模式按队列顺序
执行并逐张显示进度。

## 检测效果

![巴士场景](outputs/detection/bus_en.jpg)

![桌面场景](outputs/detection/desk_en.jpg)

![办公区](outputs/detection/workspace_en.jpg)

![融合对比](outputs/detection/fusion_comparison.png)

三张图都由混合检测器在置信度 0.25 下产生。对比图把同样场景下的「仅世界模型」（灰色）与「COCO 融合
后」（蓝色）放在一起：合影里的人体框从 0 变成 18，每个场景的目标数都有增加。合影本身因隐私原因
不公开，只展示计数。

## 类别清单

共 191 类：你列出的 190 项（厨房与餐具、家电、家具、卧室、卫浴、衣物、鞋履、包袋、电子设备、办公、
清洁、工具、园艺、交通、食品、文娱）再加上 `Person`，这样有人的照片也能画出人体框。

| 分组 | 示例 | 数量 |
| --- | --- | --- |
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
├── src/detection/
│   ├── preprocess.py        # letterbox 与张量构造
│   ├── postprocess.py       # 解码 + 按类别 NMS
│   ├── detector.py          # ONNX 会话封装（限制线程数）
│   ├── hybrid.py            # COCO + 世界模型融合
│   ├── tracker.py           # 卡尔曼 + 匈牙利多目标跟踪
│   ├── video.py             # 通过 ffmpeg 写 H.264（OpenCV 兜底）
│   ├── labels.py            # 191 类名称、中文标签与配色
│   └── coco_map.py          # COCO -> Vestra 类别映射
├── scripts/
│   ├── fetch_model.py       # 从 Release 下载并校验 SHA-256
│   ├── detect.py            # 单图命令行
│   ├── make_demo_clip.py    # 合成平移演示片段
│   ├── track_video.py       # 检测 + 跟踪 -> mp4、JSON、拼图
│   └── benchmark.py         # 耗时分解与吞吐图
├── tests/test_tracker.py    # 10 个单元测试：编号、遮挡、类别
├── docs/                    # Studio（GitHub Pages）
│   ├── index.html, style.css
│   ├── app.js               # 图片 / 实时 / 批量界面、双语、分析、导出
│   ├── vcore.js             # 解码、NMS、跟踪器（与 Worker 共用）
│   ├── worker.js            # ONNX Runtime Web 推理，脱离主线程
│   └── assets/              # 模型、标签、示例图、演示片段
├── outputs/
│   ├── detection/           # 标注后的照片
│   ├── tracking/            # tracked.mp4、tracking.json、拼图
│   ├── bench/               # latency.csv/json 与图
│   └── figures/             # 旧分类器的图表（保留）
└── samples/                 # 10 张照片、演示片段、致谢
```

## 模型与致谢

- 检测器：**YOLO-World v2-S**（开放词表，内置 191 个文本提示）与 **YOLO11n**（COCO），由 Ultralytics
  导出。权重为 **AGPL-3.0**，因此本仓库整体也是 AGPL-3.0——见 [LICENSE](LICENSE) 与
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 两个 ONNX 文件都从本仓库 Release `v2.0.0` 下载，并按固定的 SHA-256 校验。
- 示例照片：`bus.jpg` / `zidane.jpg` 来自 Ultralytics 演示素材，另外八张来自 Unsplash，署名见
  [`samples/credits.json`](samples/credits.json)。
- `samples/demo_pan.mp4` 是合成的：由 `scripts/make_demo_clip.py` 在这两张照片上滑动窗口生成。

## 局限

- **零样本，未微调。** 开放词表检测在相似类别（`Cup`/`Mug`/`Glass`、`Sofa`/`Armchair`）和很小的
  物体上弱于有监督检测器。
- **标签页里同时只驻留一个模型。** 页面常驻 11 MB 的 COCO 模型，只有选择 191 类时才加载 51 MB 的
  模型，因为低内存标签页扛不住两个。
- **WebAssembly 单线程。** GitHub Pages 无法使用 `SharedArrayBuffer`，浏览器路径比 Python 路径慢
  数倍。
- **跟踪只依赖 IoU 与运动。** 同类物体高速交叉时可能换号，没有外观特征或重识别。
- **没有分割，也没有按类阈值。** 实时模式只有一个全局置信度阈值。

## 路线图

- 在小型精选数据集（厨房、桌面、衣柜）上微调开放词表检测器。
- 把 191 类模型蒸馏成更轻的学生模型，争取浏览器端亚秒级推理。
- 增加按类别阈值与「隐藏低置信度」开关。
- 给跟踪器加外观嵌入，处理同类交叉与更长遮挡。
- 导出 TFLite 版本，支持移动端离线使用。

## 实验研究：概率场景推理

新增可选 Python 研究模块：单调置信度校准、从标注数据学习的二元成对马尔可夫随机场（MRF）、带阻尼的置信传播、分布偏移压力测试及独立的二状态贝叶斯存在性滤波器。不修改现有浏览器功能或默认检测流程；暂不提供训练好的场景模型，也不宣称真实图像准确率已提升。

- [方法、标注格式、消融实验与复现命令（英文）](research/scene_reasoning.md)
- 无需模型权重即可运行测试：`python tests/test_scene_reasoning.py`。
