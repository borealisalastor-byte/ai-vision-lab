# Vestra · 191 种日常物品，在浏览器里直接识别

[English](README.md) | **简体中文**

[![在线演示](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E6%BC%94%E7%A4%BA-%E6%B5%8F%E8%A7%88%E5%99%A8%E5%8D%B3%E5%8F%AF%E8%AF%95-2F6BFF?style=flat-square)](https://borealisalastor-byte.github.io/ai-vision-lab/)
[![类别](https://img.shields.io/badge/%E6%97%A5%E5%B8%B8%E7%B1%BB%E5%88%AB-191-12B76A?style=flat-square)](#类别清单)
[![运行时](https://img.shields.io/badge/%E8%BF%90%E8%A1%8C%E6%97%B6-ONNX%20%2B%20WebAssembly-005CED?style=flat-square)](https://onnxruntime.ai/)
[![许可证](https://img.shields.io/badge/license-AGPL--3.0-blue?style=flat-square)](LICENSE)

上传一张厨房、书桌、衣柜或客厅的照片，Vestra 会把认出的日常物品逐个框出来——共 191 类，从盘子、马克杯到笔记本电脑、锤子和瑜伽垫。检测通过 WebAssembly 在本地完成，图片不会被上传。

**在线体验：** https://borealisalastor-byte.github.io/ai-vision-lab/

> 这个仓库原先做的是 Fashion-MNIST 服饰分类。分类器代码与图表仍保留在 `src/` 和 `outputs/` 中，但项目主线已经切换为 191 类物体检测。

---

## 改了什么

| 之前 | 现在 |
| --- | --- |
| 一张图只判断一件衣服 | 一张照片里多个物体，逐个画框 |
| 10 个服饰类别 | **191 个日常类别**（你给的 190 项 + `Person`） |
| 只有分类结果 | 检测：边框、类别、置信度、按类计数 |
| 静态结果图 | 上传自己的照片，页面内直接看结果 |

## 本地运行

```bash
pip install -r requirements.txt
python scripts/fetch_model.py            # 下载 omni191.onnx（62 MB (YOLO-World 50.8 + COCO 11)，SHA-256 校验）
python scripts/detect.py samples/bus.jpg
```

自带公交车照片的真实输出（480 输入，CPU）：

```text
bus.jpg  810x1080  63.6 ms  6 objects
  Bus 公交车                  0.79  [17, 226, 802, 760]
  Coat 外套                  0.37  [56, 449, 204, 706]
  Jacket 夹克                0.45  [222, 474, 346, 724]
  Jeans 牛仔裤                0.33  [53, 690, 206, 859]
  Person 人                 0.31  [668, 395, 807, 878]
  Person 人                 0.28  [48, 394, 246, 906]
```

标注图写入 `outputs/detection/`。可用参数：`--conf 0.4`（更严格）、`--no-zh`（只显示英文）、`--model`（换自定义 ONNX）。

浏览器演示：

```bash
python -m http.server 8000 -d docs
# 打开 http://localhost:8000
```

页面**默认英文**，底部的「中文」按钮会切换全部文案，包括物体名称。内置 8 个示例场景、拖拽上传、置信度滑块和按类别汇总。

页面默认进入**快速模式**（COCO 80 类，约 1.3 秒，对人物最稳），避免低内存标签页同时驻留两个模型；点「完整 · 191 类」会按需加载开放词表模型（约 3.2 秒一张），加载失败时自动留在快速模式而不是整页报错。

## 工作原理

![处理流程](docs/assets/detection_pipeline.png)

1. **Letterbox 480×480** —— 保持比例缩放、补边并归一化，全部在浏览器内完成。
2. **YOLO-World v2-S ONNX + COCO YOLO11n** —— 开放词表检测器，文本嵌入里已经编码了 191 个类名（62 MB (YOLO-World 50.8 + COCO 11) fp32，opset 17）。
3. **解码 + 按类别 NMS** —— COCO 模型给出的人框与 191 类结果合并，再把 `(1, 195, 4725)` 的原始输出解成候选框，同类重叠框做抑制。
4. **绘制与汇总** —— 坐标缩放回原图，画框并按类别汇总数量与最高置信度。

## 实测性能

| 运行位置 | 输入 | 单张耗时 | 模型体积 |
| --- | --- | --- | --- |
| Python + ONNX Runtime（CPU，32 核） | 480×480 | 47–64 ms | 62 MB (YOLO-World 50.8 + COCO 11) |
| 浏览器 + WebAssembly（笔记本，单线程） | 480×480 | 1.6–3.5 秒 | 62 MB (YOLO-World 50.8 + COCO 11) |

浏览器慢，是因为开放词表模型要保留 191 个类别嵌入、骨干也更重。页面会显示加载状态，首次推理包含预热。

## 检测效果

![公交车场景](outputs/detection/bus_zh.jpg)

![书桌场景](outputs/detection/desk_zh.jpg)

![工作台场景](outputs/detection/workspace_zh.jpg)

![融合前后对比](outputs/detection/fusion_comparison.png)

以上结果均由双模型融合在置信度 0.25 下产出。对比图展示了同一批图片在“只用世界模型”（灰色）与“融合 COCO”（蓝色）下的差异：合影中的人框从 0 变成 18，三张图的目标总数都有提升。出于隐私考虑，合影原图不对外发布，只展示统计数字。

## 类别清单

共 191 类：你列出的 190 项（厨房餐具、家电、家具、卧室、卫浴、衣物、鞋包、电子、办公、清洁、五金、园艺、交通、食品、文娱），外加一个 `Person`，让有人的照片能框出人。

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
├── src/detection/          # letterbox、解码/NMS、ONNX 封装、191 类标签
│   ├── preprocess.py
│   ├── postprocess.py
│   ├── detector.py
│   └── labels.py
├── scripts/
│   ├── fetch_model.py      # 从 Release 下载并校验 SHA-256
│   └── detect.py           # 命令行检测并输出标注图
├── docs/                   # 浏览器演示（GitHub Pages）
│   ├── index.html、app.js、style.css
│   └── assets/             # omni191.onnx、classes.json、样例图、流程图
├── tools/make_detection_diagram.py
├── samples/                # 10 张实拍图 + credits.json
├── outputs/detection/      # 标注结果
└── src/                    # 原 Vestra 分类器代码（保留作参考）
```

## 模型与致谢

- 检测器：**YOLO-World v2-S**（开放词表），由 Ultralytics 导出并内置 191 个文本提示；权重为 **AGPL-3.0**，因此本仓库同样以 AGPL-3.0 发布，见 [LICENSE](LICENSE)。
- 模型从本仓库 Release `v2.0.0` 下载，并用固定 SHA-256 校验。
- 示例图片：`bus.jpg`/`zidane.jpg` 来自 Ultralytics 示例资源；其余 8 张为 Unsplash 照片，作者与来源记录在 [`samples/credits.json`](samples/credits.json)。

## 已知限制

- **零样本，未微调。** 开放词表检测弱于有监督检测器：相似物体会误判（马克杯 vs 杯子、钱包 vs 手机），极小物件（订书钉、回形针、牙线）容易漏。
- **51 MB 下载、浏览器单张1.6–3.5 秒。** Python 路径为 47–64 ms。
- 相似类别会互相竞争：`Cup`/`Mug`/`Glass`、`Sofa`/`Armchair`、`Shirt`/`T-shirt` 经常混淆。
- 不做跟踪、分割，也不支持按类别单独设阈值。

## 后续计划

- 用少量人工标注数据微调 YOLO-World，优先提升厨房、书桌、衣柜三类场景。
- 把 191 类模型蒸馏成更轻的学生模型，让浏览器端降到 1 秒以内。
- 增加分类别阈值与「隐藏低置信度」开关。
- 导出 TFLite，支持移动端离线使用。