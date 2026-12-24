# 从整体验证到原始扫描的失效复核

[交互式复核](https://chunecnu.github.io/DriveAgent-3D/) · [平台讲解](diagnosis.mp4) · [连续操作](live.mp4) · [五份预测交叉核验](shared-failures.md)

[公开站](https://chunecnu.github.io/DriveAgent-3D/)可直接回放已有预测、复算指标并向 Agent 提问。统计和可视化在浏览器执行，云端对话受共享额度限制。新模型的完整评测归档需在 [Python 工作台](../../README.md#快速开始)接入。下方的快捷命令和工具实现对应本地版。

网页复现入口　[检测、分割与跟踪](../diagnostics.md#trace) · [驾驶影响](../diagnostics.md#response) · [无标注挖掘与验收](../diagnostics.md#blind) · [按画面帧号追问](../app/frame-focus.js)

## 统计口径

三套验证归档各选一份 RangeProto 预测。每帧只计一次。统计在各数据集自己的类别空间内进行，合计行仅累计工作量。这里不计算跨标签体系的 mIoU。

| 验证归档 | 帧 | 有效点 | 行人诊断 → 事件 | 交通参与者低召回 → 持续失效 |
|---|---:|---:|---:|---:|
| nuScenes | 6,019 | 150,248,550 | 9,621 → 2,937 | 12,596 → 179 |
| SemanticKITTI 08 | 4,071 | 476,757,723 | 1,418 → 138 | 2,642 → 148 |
| Waymo | 5,976 | 926,724,015 | 8,272 → 2,869 | 10,208 → 610 |
| 合计 | 16,066 | 1,553,730,288 | 19,311 → 5,944 | 25,446 → 937 |

[下载归档版本及统计明细](examples/validation.csv) · [核验脚本](../../tools/check_shared_failures.py) · [跨模型结果 JSON](examples/shared-summary.json) · [逐帧逐模型 CSV](examples/scene-0931.csv)

### 检索与原始点复核

[索引构建](../../drive_agent_3d/seg_eval/audit/build.py) 保存帧信息、真值对象和按模型统计的直方图。[复核路径](../../drive_agent_3d/seg_eval/audit/catalog.py) 依据归档版本、帧签名、预测摘要与原始点索引找回证据。跨帧关联以目标为单位，扫描点行号只在对应帧内有效。

在 SemanticKITTI 08 分割评测中选择 LitePT-S RangeProto 和全序列。进入动态目标分析，保持默认筛选与排序，依次输入下列指令。

1. `动态目标分析 骑行者`
2. `打开动态案例 23`
3. `这名骑行者在当前帧错成了什么？请查一下前后各一帧，简短列出命中点数和结论。`

前两步为[确定性快捷命令](../../drive_agent_3d/seg_eval/audit/motion_agent.py)。开放追问由[模型运行器](../../drive_agent_3d/scene_agent.py)结合已校验的当前帧证据或[结构化工具](../../drive_agent_3d/seg_eval/audit/agent.py)处理。切换条件或版本后排名可能变化，复核目标应以实例 35、扫描 003120 为准。前后两帧分别命中 626/626、748/748，中间帧仅命中 12/695，其他 683 个点全部分成 motorcyclist。该结果支持短时类别混淆，原因需要另行验证。

### 事件条目与覆盖

[基础规则](../../drive_agent_3d/seg_eval/audit/events.py) 共 16 类，第 17 项为可选「任一漏分点」。默认[事件合并](../../drive_agent_3d/seg_eval/audit/incidents.py)取 11 个实例级规则。在同一连续目标轨迹中，对闭区间求交叠并集，传递合并，单纯相邻不合并。按归并区间重新累计逐帧直方图。条目降幅为 (19,311 − 5,944) / 19,311 ≈ 69.2%。人时收益需独立计时。序列 08 的行人漏分点覆盖为 57,315 / 58,392 ≈ 98.2%，其余包括 772 个未进入事件的点和 305 个筛除或未关联点。

### 动态目标与持续语义失效

[运动分析](../../drive_agent_3d/seg_eval/audit/motion.py)在统一世界坐标中估计目标速度。接近速度使用到自车的水平距离缩短量除以实际时间差。位姿缺失或速度不可靠时标为未知。SemanticKITTI 使用原生 ID，nuScenes 使用同类真值框唯一归属，Waymo 使用估计关联。行为与遮挡均为复核线索。

[错分影响](../../drive_agent_3d/seg_eval/audit/impact.py) 单独按召回率 ≤ 50% 切分低召回片段。父片段内至少有一段连续 0.5 秒，每帧至少 10 个目标真值点且过半分入非交通参与者类，就计一次持续失效。时长改为 0.3 / 0.5 / 1.0 秒时，三套归档分别入选 1,337 / 937 / 492 段。前方走廊、直行、有效接近速度等条件进一步确定优先级。分级用于工程复核，无法直接解释为事故概率。

[五组归档交集](shared-failures.md) 采用另一套条件。距离严格小于 30 米、每帧至少 1 个关联真值点、连续至少 3 帧，五份预测均全漏且全分入环境，得到 109 段。scene-0931 的第 9–26 帧是完整观察窗，其中第 15–26 帧位于 30 米内。交互回放额外提供第 27 帧作为恢复对照。

## 证据与复现

- [SemanticKITTI 评审报告](examples/semantic-kitti-impact.pdf) · [nuScenes 评审报告](examples/nuscenes-impact.pdf)
- [完整评测说明与归档接入](../segmentation-audit.md) · [错分影响](../impact.md)
- [单元测试](../../tests/test_seg_audit.py) 使用合成小样本覆盖边界条件。在项目根目录可运行 `python -m unittest discover -s tests -p 'test_seg_audit.py'`。真实统计需在配好数据和对应版本的工作站复算。

数据来源为 [nuScenes](https://www.nuscenes.org/terms-of-use)、[SemanticKITTI](https://semantic-kitti.org/) 与 [Waymo Open Dataset](https://waymo.com/open/) 。Waymo 在新增演示中仅展示汇总与统计图。
