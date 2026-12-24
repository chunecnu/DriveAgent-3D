# DriveAgent-3D · 自动驾驶感知 Bad Case 挖掘

从整套点云预测中找出持续漏分、误报和跟踪换号。用自然语言定位场景和目标，逐帧核对**分割、检测与跟踪**结果，再导出带点云证据的诊断报告。

**3 套验证集 · 16,066 帧 · 15.54 亿有效点**　｜　[行人事件去重](#从整个验证集找问题)后，复核条目减少 **69.2%**

[**在线体验**](https://chunecnu.github.io/DriveAgent-3D/)　·　[**打开联合诊断**](https://chunecnu.github.io/DriveAgent-3D/#scan/joint)　·　[61 秒实录](https://chunecnu.github.io/DriveAgent-3D/badcase/live.mp4)　·　[报告样例](https://chunecnu.github.io/DriveAgent-3D/badcase/examples/semantic-kitti-impact.pdf)　·　[功能图册](docs/badcase/README.md)　·　[本地部署](#快速开始)

**两套模型都检出了这辆卡车，多帧模型却少认出 2,144 个卡车点。**

[![nuScenes 场景 0915 第 12 帧，单帧模型正确识别 4,268 个卡车点，多帧模型仅识别 2,124 个。橙色为错分成小汽车的点。](docs/badcase/figures/27-joint-truck.png)](https://chunecnu.github.io/DriveAgent-3D/#scan/joint)

两图按同一视角重绘了这辆卡车的 **4,856 个真值点**。右图中，车身侧面大片区域被错分为小汽车。第 11、12 帧都有检测框，跟踪 ID 也保持不变。这就把问题定位到了**卡车与小汽车的语义混淆**。

## 用一分钟复现这次诊断

1. 在电脑上打开[联合诊断](https://chunecnu.github.io/DriveAgent-3D/#scan/joint)，点 **重置 → 失效归因 → 分割弱 · 框与 ID 保留**。第一条是 `scene-0915` 第 12 帧的卡车。
2. 将下面这句话发给右侧的诊断 Agent，观察画面从第 12 帧切到第 11 帧。

   > 比较当前卡车的单帧和多帧结果，说明框是否检出、语义少命中多少点、主要错成什么。再看前一帧，ID 有没有变化？

3. 点 **下一帧** 回到第 12 帧，核对下表。沿每一列比较前后帧，两个模型的 ID 各自编号。

| 同一辆卡车 | 单帧模型 · 命中 / 真值 | 多帧模型 · 命中 / 真值 | 多帧模型错分为小汽车 |
| --- | ---: | ---: | ---: |
| 第 11 帧 | 8,878 / 8,878　ID 35 | 8,878 / 8,878　ID 34 | 0 点 |
| 第 12 帧 | 4,268 / 4,856　ID 35 | 2,124 / 4,856　ID 34 | **2,732 点** |

前一帧两套模型都正确识别了所有卡车点。第 12 帧点召回率相差 **44.15 个百分点**。两套 LitePT-S DetSeg 权重不同，还需固定权重才能判断历史扫描的影响。

<details>
<summary><b>看实测截图和 Agent 追问</b>　如何确认切帧后仍在分析同一辆车？</summary>

[第 12 帧的原始工作台画面](docs/badcase/figures/31-truck-evidence.png)中，白色虚线是真值框，黄线是检测框。下图是提问后切到第 11 帧的网页，目标编号仍以 `b280db8e` 开头。

![正式网页中，Agent 切换到同一辆卡车的第 11 帧，回答保留第 12 帧的对照数据。](docs/badcase/figures/30-agent-frames.png)

停在第 11 帧时，可以接着问下一帧。

> 从画面这一帧往后一帧。同一辆卡车，多帧输入这两帧的在线 ID 和语义命中数各是多少？80字内。

本次实测中，Agent 回到第 12 帧并给出了两帧的在线 ID。

> 第12帧：在线ID 34，语义命中2124/4856点。第11帧：在线ID 34，语义命中8878/8878点。两帧ID不变。

Agent 绑定当前场景、真值实例和画面帧号。GPT 解析“往后一帧”这样的相对指令，浏览器切帧并取回两帧的逐点统计，再让 GPT 解读。系统同时保留起点和终点，避免追问时重复跳帧。[切帧逻辑](docs/app/frame-focus.js) · [联合诊断工具](docs/app/joint-page.js) · [复现步骤](docs/diagnostics.md#trace)

</details>

## 从整个验证集找问题

| 工程问题 | 筛查方法 | 实测结果 |
| --- | --- | --- |
| 同一行人被多条规则反复报错，实际要看几次？ | [事件归并](https://chunecnu.github.io/DriveAgent-3D/#review/dedup)按同一轨迹合并时间重叠的片段，保留最差帧 | 19,311 条记录归并为 **5,944 个事件**，复核条目减少 **69.2%** |
| 哪些目标持续被当成环境？ | [错分影响](https://chunecnu.github.io/DriveAgent-3D/#review/impact)筛选持续至少 0.5 秒、每帧至少 10 个真值点且过半错入环境的片段 | 25,446 个低召回片段中有 **937 段**满足条件 |
| 分割弱时，检测还能找到目标吗？ | [联合诊断](https://chunecnu.github.io/DriveAgent-3D/#scan/joint)在 nuScenes 多帧预测中逐目标核对框与语义 | 32,469 个点召回率 ≤ 50% 的目标帧中，**1,184 个仍有框** |
| 改进跟踪后，还有哪些新增换号？ | [关联对照](docs/diagnostics.md)固定单帧检测框，用 30,445 个汽车帧对比较旧版和双阈值策略 | 换号从 **557 次降到 146 次**，消除 549 次，同时新增 138 次 |

前两项在三个数据集上各取一份 RangeProto 预测。后两项统计 nuScenes 联合预测，同一目标出现十帧计十个目标帧。[数据与计算口径](docs/badcase/technical-notes.md)

### 只够人工复核 100 段，先看哪些？

打开 [nuScenes 全量分析](https://chunecnu.github.io/DriveAgent-3D/#scan/nuscenes)，保留默认 RangeProto 和全部场景。选 **无标注挖掘 → 综合信号**，复核段数填 **100**，每场上限填 **0**（不限）。点「生成候选」时只看模型分歧、跨帧变化和框内语义等线索。确定清单后，点「揭盲验收」再查真值。

![复核 100 段，综合信号盲选命中 77 段，100 次等预算随机抽取平均命中 39.73 段。其中 43 段连推荐帧和类别也命中。](docs/badcase/figures/28-blind-review.png)

**100 段中命中 77 段，约为同预算随机抽取均值的 1.94 倍。** 排在第一的 [scene-0522 第 32 帧](docs/badcase/figures/32-trailer.png) 有 948 个点被预测为挂车，揭盲后该帧的挂车真值点为 **0**。这类整片误报也能被选中。

<details>
<summary>77 段命中、43 段精确定位与 13.85% 覆盖率分别怎么算？</summary>

- 按场景切成不重叠的两秒窗口。默认归档共 1,404 个窗口，556 个包含问题。每窗最多推荐一个帧和类别组合。
- 任一帧某类真值点 ≥ 20 且召回率 ≤ 20%，或预测点 ≥ 20 且精确率 ≤ 20%，该窗计一次命中。入选的 100 段中有 77 段符合，43 段在推荐帧和推荐类别上直接命中。
- 这 77 段覆盖全部 556 个问题窗口的 **13.85%**。随机基线使用相同预算和每场上限，固定种子重复 100 次。开发时已查看这份验证归档，结果仅描述本次回放。
- 自带无标签 JSONL 可在浏览器生成候选和送标清单。缺少真值时不计算命中率。[数据格式与揭盲规则](docs/diagnostics.md#blind) · [排序与验收代码](docs/app/mine-core.js)

</details>

### 模型恢复识别前，自车已经行驶了多远？

在 [nuScenes 全量分析](https://chunecnu.github.io/DriveAgent-3D/#scan/nuscenes) 中选择 **驾驶影响 → 按响应距离复核**，打开 `scene-0795` 的卡车。第 28–31 帧每帧只有 1–6 个卡车点，全部漏分。第 32 帧点数升到 36，模型全部命中。

[![从第 28 帧算起，自车行驶 25.65 米时进入恢复段，到第 34 帧连续三帧满足条件。](docs/badcase/figures/29-recovery.png)](docs/badcase/figures/33-driving.png)

**恢复起点和确认时刻相差两帧。** 系统要求连续 3 帧召回率严格超过 50%，确认后回记首帧。25.65 米是这段时间内自车的累计行程。结合[原始鸟瞰图与轨迹](docs/badcase/figures/33-driving.png)可见这辆车在路径带外，不能据此推断碰撞风险。[驾驶影响的计算方法](docs/diagnostics.md#response)

### 哪些漏分在换模型后仍然存在？

[打开五组模型的同一帧](https://chunecnu.github.io/DriveAgent-3D/#review/compare)。在 `scene-0931` 第 9–26 帧，自车与行人的水平距离从 43.6 米缩短到 14.3 米。**连续 18 帧、8.35 秒**，五份预测都将这名行人的 126 个关联真值点分成了人造物或植被。

[![五组预测在 18 帧内都未命中行人，目标距离逐帧缩短。](docs/badcase/figures/24-shared-failure.png)](https://chunecnu.github.io/DriveAgent-3D/#review/compare)

将条件收紧到 **30 米内、连续至少 3 帧、五组预测均全漏且全部分入环境**，共找到 **42 个场景、96 名关联行人、109 个片段**。上例只有第 15–26 帧落在 30 米内。[逐帧证据与复算](docs/badcase/shared-failures.md)

## 导出带点云证据的诊断报告

在「诊断报告」或联合诊断的「图文报告」中保留筛选条件、统计图、代表帧和验证建议。导出独立 HTML 或打印为 PDF，批量复核可另存 CSV、JSON。

[![错分影响报告样例，摘要和真实点云证据页。](docs/badcase/figures/26-impact-report.png)](https://chunecnu.github.io/DriveAgent-3D/badcase/examples/semantic-kitti-impact.pdf)

[SemanticKITTI 报告](https://chunecnu.github.io/DriveAgent-3D/badcase/examples/semantic-kitti-impact.pdf)　·　[nuScenes 报告](https://chunecnu.github.io/DriveAgent-3D/badcase/examples/nuscenes-impact.pdf)　·　[功能图册与操作实录](docs/badcase/README.md)　·　[2 分 44 秒演示](https://chunecnu.github.io/DriveAgent-3D/badcase/demo.mp4)

## 数据覆盖与功能入口

公开网页可直接分析 **nuScenes 和 SemanticKITTI 的 10,090 帧**。使用自己的 [Waymo 归档](https://chunecnu.github.io/DriveAgent-3D/#scan/waymo-play)可在浏览器内回放，并加入[三库对照](https://chunecnu.github.io/DriveAgent-3D/#scan/compare)。完整 Waymo 归档不随站点分发。

| 分割评测 | 类别 | 验证帧 | 有效点 | 预测归档 |
| --- | ---: | ---: | ---: | ---: |
| [nuScenes](https://chunecnu.github.io/DriveAgent-3D/#scan/nuscenes) | 16 | 6,019 | 150,248,550 | 5 |
| [SemanticKITTI 08](https://chunecnu.github.io/DriveAgent-3D/#scan/semantickitti) | 19 | 4,071 | 476,757,723 | 4 |
| Waymo | 22 | 5,976 | 926,724,015 | 2 |
| **合计** | | **16,066** | **1,553,730,288** | **11** |

每帧只计一次，模型分开评测。联合诊断使用 nuScenes 6,019 帧配对预测。在线站点读取已有结果，无需连接本地 GPU。Agent 使用共享额度，点云复核、统计和报告可独立使用。

<details>
<summary><b>按任务查找功能</b>　分组统计、轨迹、长尾、规则、回放与新模型接入</summary>

| 任务 | 从这里开始 |
| --- | --- |
| 查距离、速度和稀疏程度的影响 | [全量分析](docs/full-analysis.md) → 错误分布、采样分析。点选距离 × 实例点数分组，对照错分方向、观测量和区间估计。 |
| 判断哪些样本值得再采 | [能力边界](docs/diagnostics.md)按场景或连续帧块重采样。对比不同点数门槛下新增和移出的目标，再看联合诊断的「长尾组合」。 |
| 分清瞬时波动与持续失效 | [骑行者三帧回放](https://chunecnu.github.io/DriveAgent-3D/#review/rider) · [横穿候选](https://chunecnu.github.io/DriveAgent-3D/#review/crossing) · [车辆接近](https://chunecnu.github.io/DriveAgent-3D/#review/approach) · [疑似遮挡后恢复](https://chunecnu.github.io/DriveAgent-3D/#review/recovery) |
| 查看规则与去重细节 | [16 类基础规则与 1 项可选条件](docs/badcase/figures/04-rule-map.png)。默认采用 11 个实例级规则。同一实例只合并重叠时段，相邻且无交集的片段保留。 |
| 复核误判对驾驶的影响 | [分级依据](docs/impact.md#分级依据与边界)结合错分方向、目标位置、接近速度与持续性确定复核顺序。[驾驶路径](docs/diagnostics.md)可检查自车与目标经过同一位置的时间差。 |
| 切换场景和感知图层 | [点云分割](https://chunecnu.github.io/DriveAgent-3D/#workbench/seg) · [检测与分割](https://chunecnu.github.io/DriveAgent-3D/#workbench/joint) · [目标跟踪](https://chunecnu.github.io/DriveAgent-3D/#workbench/track) · [占用预测](https://chunecnu.github.io/DriveAgent-3D/#workbench/occ) |
| 接入自己的预测 | [分割索引与归档](docs/segmentation-audit.md) · [错分影响与报告](docs/impact.md) · [公开站功能范围与部署](deploy/edge/README.md) |

</details>

<a id="环境与验收"></a>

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

<details>
<summary><b>复现检查</b>　验证公开归档与本机索引</summary>

在仓库根目录使用 Node.js 24 读取公开归档。以下检查不发送付费对话请求。

```bash
node tests/check_public_archive.mjs
node tests/check_full_scan.mjs
node tests/check_joint_review.mjs
node tests/check_advanced.mjs
node tests/check_agent_context.mjs
```

安装 Python 依赖后运行单元测试。最后一条命令还需要配置本地数据与索引。

```bash
.venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B -m tools.check_archive --samples 9
```

[代码与评测核查记录](docs/quality-review.md) · [中文手册](docs/user_guide.md) · [English guide](docs/user_guide.en.md)

</details>

## 数据来源

分割点云示例和诊断标色基于 [nuScenes · Motional / Caesar 等](https://www.nuscenes.org/terms-of-use)、[SemanticKITTI · Behley 等](https://semantic-kitti.org/dataset) 和 [KITTI · Geiger 等](https://www.cvlibs.net/datasets/kitti/)。请遵守相应数据条款及 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。[Waymo Open Dataset · Waymo LLC](https://waymo.com/open/) 的完整数据需自行取得。
