# DriveAgent-3D

**面向自动驾驶的点云感知 Bad Case 自动化挖掘与智能诊断平台**

从大规模验证集的逐点预测出发，自动发现长尾失效、定位原始点云证据并生成图文报告。支持更换模型后复用同一套评测流程，帮助感知算法工程师将逐帧筛查集中到高价值案例。

[**在线交互演示 · 逐帧查看五组预测**](https://chunecnu.github.io/DriveAgent-3D/)　·　[工作台连续操作 · 61 秒](docs/badcase/live.mp4)　·　[算法与统计复现](docs/badcase/technical-notes.md)

### 从验证集定位失效

[**全量分析**](https://chunecnu.github.io/DriveAgent-3D/#scan) · [**跨库采样对照**](https://chunecnu.github.io/DriveAgent-3D/#scan/compare) · [操作、统计口径与 Agent 示例](docs/full-analysis.md)

从一套验证归档开始，沿距离、目标点数和速度定位失效，点击热力图回到点云。跨库对照同时展示可比样本覆盖率、标准化全漏率和抽帧复核的遗漏比例。默认使用两套公开归档，在自己的浏览器打开本机 Waymo 归档后可分析三库。

### 从模型失效到人工复核

| 要回答的问题 | 操作路径 | 可以核查的结果 |
| --- | --- | --- |
| 语义弱时，检测与跟踪还保留了什么 | [联合诊断](https://chunecnu.github.io/DriveAgent-3D/#scan/joint) → 失效归因 | 多帧输入下 32,469 个低召回目标帧仍有 1,184 个检出。点开「框与 ID 保留」查看同一目标的两份点云与 ID |
| 识别稳定下来前，自车行驶了多少米 | [全量分析](https://chunecnu.github.io/DriveAgent-3D/#scan/nuscenes) → 驾驶影响 | scene-0795 的卡车从 28 帧开始低召回，32 帧开始恢复，34 帧确认。用时间轴区分恢复与确认 |
| 只有一百段复核预算，先看哪些预测 | [全量分析](https://chunecnu.github.io/DriveAgent-3D/#scan/nuscenes) → 无标注挖掘 | 生成候选，再揭盲验收。分别核对片段、峰值帧与类别、随机基线。也可导入无标签 JSONL，在本机生成送标清单 |

### 原有诊断入口

| 入口 | 从哪里开始 | 可以复核的证据 |
| --- | --- | --- |
| [驾驶路径与能力边界](https://chunecnu.github.io/DriveAgent-3D/#scan/nuscenes) | 打开「驾驶路径 → 指定场景、实例与路径起点 → scene-0914」 | 第 29 帧固定起点，分别核对第 32、33 帧的路径带位置与语义命中，沿「能力边界」查看置信区间与门槛差集 |
| [检测、分割与跟踪联合诊断](https://chunecnu.github.io/DriveAgent-3D/#scan/joint) | 点「近邻换号 · 0524」，再看「关联对照」 | 在同一真值目标核对两组检测框、逐点预测及邻帧轨迹编号，隔离检测变化与关联策略变化 |
| [Waymo 本机点云回放](https://chunecnu.github.io/DriveAgent-3D/#scan/waymo-play) | 选择自己设备上含 3D 点云的 `.dascan`，选场景与帧段 | 逐帧真值、预测、错分与模型变化，支持连续切场景和单独分析。公开仓库不分发该文件 |

[查看复现步骤、统计口径与 Agent 提问](docs/diagnostics.md)

### 直接操作公开工作台

[跨模型漏分](https://chunecnu.github.io/DriveAgent-3D/#review/compare) · [骑行者逐点复核](https://chunecnu.github.io/DriveAgent-3D/#review/rider) · [自选场景与帧段](https://chunecnu.github.io/DriveAgent-3D/#workbench/seg) · [联合检测与分割](https://chunecnu.github.io/DriveAgent-3D/#workbench/joint) · [单目标跟踪](https://chunecnu.github.io/DriveAgent-3D/#workbench/track)

桌面浏览器可直接选择模型、类别和帧段，在点云上检查错误。试着问「这个行人在五个模型中分别命中了多少点」，切换一帧再问「现在这一帧呢」。展开回答下方的工具参数与数据依据即可复核。公开站采用离线预测归档，浏览器统计，云端 GPT 解析问题并解读证据。

- **分割分析**覆盖 nuScenes 和 SemanticKITTI 的 10,090 帧、627,006,273 个有效点。下文三套数据集的研究规模另含 Waymo，公开站只提供获准的 Waymo 汇总。
- **nuScenes 感知回放**可选 850 个场景的 34,149 帧标注。各项预测按真实归档提供，不能把标注帧总数当作每个模型都有预测的帧数。
- [发布、验证与功能范围](deploy/edge/README.md) 记录了公开数据边界、导出格式和服务依赖。

[![同一骑行者三个连续帧的真实分割结果，点击查看演示](docs/badcase/replay.gif)](docs/badcase/demo.mp4)

[观看 2 分 44 秒实测演示](docs/badcase/demo.mp4) · [27 张功能图解](docs/badcase/README.md) · [真实 PDF 报告](docs/badcase/examples/semantic-kitti-impact.pdf) · [安装与操作](#快速开始)

| 评测覆盖 | 时序事件去重 | 持续语义失效 | 跨模型共享失效 |
| :---: | :---: | :---: | :---: |
| **16,066 帧** · **15.54 亿点** | **69.2%** 复核条目减少 | **937** 个持续片段 | **109** 段近距行人全漏 |
| 3 套数据集 / 11 份预测归档 | 19,311 → 5,944 | 25,446 个低召回片段筛出 | 5 组预测 / 42 个场景 |

## 真实案例 · 五组模型，连续 18 帧同时漏分一名行人

nuScenes 验证集 `scene-0931` 第 9–26 帧，自车与行人的水平距离从 **43.6 m 缩短至 14.3 m**。LitePT-S、SPVCNN 与 PTv3 的五份已有预测均未识别任何行人真值点，连续约 **8.35 秒召回率为 0%**。126 个关联真值点全部被预测为人造物或植被。

![五组模型逐帧召回率与自车相对距离。](docs/badcase/figures/24-shared-failure.png)

将专项检索扩展到全部已有 nuScenes 验证归档，在 30 m 内找到 109 个五模型共同连续至少 3 帧完全漏分且全部分入环境的片段，涉及 **96 / 1,475 个关联行人实例、42 个场景**。上例为完整时间窗，第 15–26 帧处于 30 m 内。跨归档统计由独立脚本复核。每个结论可以回溯到明确的模型、场景、帧号及原始点索引。[完整证据与复现方法](docs/badcase/shared-failures.md)

## 感知评测与 Bad Case 挖掘

| 能力 | 工程应用 |
| --- | --- |
| 多维分组与混淆分析 | 按距离、方位、点云密度、类别及帧段定位指标掩盖的局部退化，从统计直接下钻到错误点。 |
| 16 类诊断 + 1 项事件条件 | 连续漏分、闪烁、类别跳变、边界误分等，多规则命中按同一目标和重叠时段归并，定位最差帧。 |
| 动态目标专项评测 | 自车位姿补偿、轨迹关联、距离 × 速度 × 点数、横穿/接近候选、疑似遮挡与识别恢复延迟。 |
| 动静态错分影响分析 | 区分参与者分入环境、环境误报为参与者、参与者内部混淆及静态设施与路面误判，结合前方距离、接近速度和持续性确定复核优先级。 |
| Agent 与自动化报告 | 将自然语言转换为结构化工具调用，完成全量筛查、专题定位、逐点证据检查、案例保存和 PDF/HTML/CSV/JSON 等导出。 |
| 联合感知可视化 | 多场景流式回放、相机与 BEV 联动、3D 检测框按类别筛选、检测分割联合模型结果展示。 |

### 诊断规则与事件去重

![16 类基础规则和 1 项可选事件条件。](docs/badcase/figures/04-rule-map.png)

![三套归档行人案例去重：19,311 个诊断片段归并为 5,944 个事件。](docs/badcase/figures/05-events.png)

默认事件分析采用 11 类实例规则，另可选择 BC-17「任一漏分点」。SemanticKITTI 08 的行人专项将 **1,418 个片段归并为 138 个事件**，覆盖全序列 98.2% 的行人漏分点。69.2% 是三套数据集归并后的复核条目减少比例。

### 动态交通参与者与时序稳定性

在 SemanticKITTI 序列 08，骑行者 #35 距自车仅 6.55 m，695 个真值点中有 683 个被误判为摩托车骑手。当前帧召回率仅 1.73%，约 0.104 秒后恢复到 100%。

![三帧点云及召回率对照。](docs/badcase/figures/01-three-scans.png)

![原始 BEV 背景、相对轨迹与不同帧的识别结果。](docs/badcase/figures/20-trail.png)

进一步分析距离与速度、横穿/接近等轨迹线索，以及点数恢复后模型何时稳定命中。[动态目标分析说明](docs/segmentation-audit.md#动态目标分析)

### 动静态错分与驾驶场景优先级

把行人判为建筑或汽车判为道路，可能导致下游丢失交通参与者语义。自行车骑手与摩托车骑手的混淆可能仍保留交通参与者信息。平台按语义方向和置信的空间、时序条件安排复核顺序，同时纳入环境误报、固定设施误判与可通行区域混淆。

![从 25,446 个低召回片段筛出 937 个持续语义失效片段。](docs/badcase/figures/25-impact-mining.png)

| 数据集 | 低召回片段 | 持续语义失效 |
| --- | ---: | ---: |
| nuScenes | 12,596 | 179 |
| SemanticKITTI | 2,642 | 148 |
| Waymo | 10,208 | 610 |
| 合计 | **25,446** | **937** |

此处统计三份 RangeProto 归档中的交通参与者。持续失效要求连续 ≥0.5 秒、每帧 ≥10 个真值点且过半误判为环境。最高优先候选还要满足前方带、自车直行及可靠接近速度条件。四级复核规则是工程筛查口径，需要结合规划回放验证实际风险。[分级定义与统计说明](docs/impact.md#分级依据与边界)

### 从自然语言分析到可交付报告

> 分析当前模型在整个验证集上的错分影响，挖掘最值得复核的持续失效专题，打开代表帧并生成完整图文报告。

![实际执行的 Agent 工具调用及点云证据。](docs/badcase/figures/15-mining.png)

统计由本地工具根据当前预测和真值计算。报告自动生成多维数据图表、真实点云证据、可能原因的排查线索、诊断建议和可跳转目录。更换模型或评测范围时重新计算结果。

![实际导出的错分影响报告摘要与证据页。](docs/badcase/figures/26-impact-report.png)

[下载完整 8 页报告 PDF](docs/badcase/examples/semantic-kitti-impact.pdf) · [导出及新模型接入](docs/impact.md)

## 全量评测覆盖

![三大数据集真实评测规模。](docs/badcase/figures/03-scope.png)

| 数据集 | 类别数 | 有效帧 | 有效点 | 归档 |
| --- | ---: | ---: | ---: | ---: |
| nuScenes | 16 | 6,019 | 150,248,550 | 5 |
| SemanticKITTI | 19 | 4,071 | 476,757,723 | 4 |
| Waymo | 22 | 5,976 | 926,724,015 | 2 |
| 合计 | | **16,066** | **1,553,730,288** | **11** |

统计每个数据集的验证范围一次，11 份归档分别计分。SemanticKITTI 使用原生实例 ID，nuScenes 使用唯一标注框内同类点，Waymo 使用聚类与位姿估计关联。

## 快速开始

使用 Python 3.13。点云边界计算需要 C++17 编译器，PDF 导出需 Pango 与中英文字体。

```bash
git clone https://github.com/chunecnu/DriveAgent-3D.git
cd DriveAgent-3D
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

在本地 `.env` 配置数据目录、预测归档和可选对话 API。三个数据源使用 `NUSCENES_ROOT`、`SEMANTICKITTI_ROOT`、`WAYMO_ROOT`。按[评测数据接入说明](docs/segmentation-audit.md)建立索引，然后启动工作台。

```bash
.venv/bin/python -m streamlit run app.py
```

打开浏览器选择数据集与「分割评测」，进入总览、分组统计、错分影响、动态目标分析、事件分析、错误案例或案例库。模型推理的附加环境和其他感知任务见[完整工作台说明](docs/workbench.md)。第三方占用与跟踪功能按需初始化子模块。

## 环境与验收

- **234 项自动化回归测试**通过（2026-12-18）。
- 11 份归档的错分专题统计均完成对账，验证中英文 PDF/HTML 共 44 份及明细导出。
- [代码与评测核查记录](docs/quality-review.md) · [评测与数据接入](docs/segmentation-audit.md) · [中文手册](docs/user_guide.md) · [English guide](docs/user_guide.en.md)

```bash
.venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B -m tools.check_archive --samples 9
```

第二个命令需要已配置的本地数据与索引。仓库提供源码、配置模板、演示材料和已核验统计，数据集、逐点预测、模型权重与运行配置需在本地准备。

点云示例根据 [SemanticKITTI · Behley 等](https://semantic-kitti.org/dataset) 和 [KITTI · Geiger 等](https://www.cvlibs.net/datasets/kitti/) 序列 08 重绘，标色与诊断来自本项目。数据衍生展示遵循原数据许可 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。

其他数据集仅展示汇总统计。[nuScenes · Motional / Caesar 等](https://www.nuscenes.org/terms-of-use) · [Waymo Open Dataset · Waymo LLC](https://waymo.com/open/)。
