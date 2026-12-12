# DriveAgent-3D

[代码与评测核查记录](docs/quality-review.md) · [单模型分割评测、导出与新预测接入](docs/segmentation-audit.md) · [本地打开评测页](http://127.0.0.1:8501/?dataset=semantickitti&task=audit)

在顶部「数据源」切换 **nuScenes**、**SemanticKITTI** 或 **Waymo**。Waymo 读取本机 Pointcept 格式的训练、验证和测试场景，可用环境变量 `WAYMO_ROOT` 指定数据目录。

从任一任务页的侧栏打开 **操作手册**，可按问题搜索使用步骤、指标解释与 Agent 指令，也可下载全文。[本机网页手册](http://127.0.0.1:8501/?guide=index) · [中文版 Markdown](docs/user_guide.md)

## 公网访问

公开服务使用独立的 Streamlit 进程，访客可免登录浏览 nuScenes、SemanticKITTI 的点云、标注与已有预测。Waymo 顶部可切换「点云回放」和「模型评估」。其他设备可在同一网址的 Waymo 回放页点「连接此浏览器」。在工作站的 Waymo 设置中确认设备码后，原网页会自动加载点云。若要同时带上当前帧段，可在工作站的 Waymo「设置 → 在我的其他设备打开」复制一次性链接。链接 10 分钟内有效，连接后的浏览器可使用 30 天。普通访客可直接查看两段验证数据的评估结果。访客案例按浏览器会话存储。电脑或手机可直接打开公网 HTTPS 网址。在可互访的同一局域网内，也可用工作站的局域网 IP 加端口 18502 访问。工作站的个人版使用本机 8501 端口。

公开网页与工作站均可在「设置 → 对话模型（OpenAI API）」切换账号可用的对话模型。公开网页按所选模型的标准文本费率记账，额度为所有访客每个自然月合计 10 美元，按北京时间每月 1 日零时切换。打开「设置」可以查看已用和预留金额。每次调用模型（含工具返回后的后续调用）都会先核算输入并预留费用，回执到达后按实际用量结算。中断后无法确认用量的调用会保留预留金额。账本位于 `.runtime/public/gpt_usage.sqlite3`，服务重启会继续使用同一账本。本地分析指令无需 GPT 额度。

管理员可用 `systemctl --user status driveagent-public-web driveagent-public` 检查公开网页与 HTTPS 隧道。在工作站执行 `systemctl --user disable --now driveagent-public.service` 可撤下公网入口。若要恢复邮箱登录入口，再运行 `systemctl --user enable --now "$HOME/DriveAgent-3D/deploy/systemd/driveagent-members.service"`。当聚合结果需要更新时，从项目目录运行 `.venv/bin/python -m deploy.export_waymo_evaluation`。

## nuScenes 联合感知

打开 [本机联合感知工作台](http://127.0.0.1:8501/?dataset=nuscenes&task=fusion)。默认显示 `scene-0003` 前五帧、LitePT-S RangeProto 验证集预测与 CenterPoint 预测框。侧栏可更换场景、帧范围和模型，分别开关语义着色、标注框与预测框。预测缺失时页面标出就绪帧数，可以切换标注或运行本机 GPU 补算。

六路相机按 nuScenes sample token 与雷达关键帧配对。采集时自车位姿、相机外参和内参共同决定框的图像投影。左下鸟瞰窗和三维视图共用起始帧自车坐标系。点相机可放大，点鸟瞰图中的框可以选中目标，拖动时间轴会同时更新各视图。右侧对话按发送时的画面查询，可要求定位前方最近的车、高亮语义类别、查询窗口 mIoU 或切换图层。

## 浏览 SemanticKITTI

选择 **SemanticKITTI** 后，按序列和原始六位扫描编号浏览 19 类点云。序列 `08` 是验证集，默认打开 `000000`。在「点云着色」中切换原始标注、反射强度或已有逐点预测。「连续多帧」可选择同一序列的 1–1000 帧，按采集时间回放，利用标定与位姿对齐到起始扫描的雷达坐标系。高亮一个或多个类别时，其余点显示为灰色。可以问助手“高亮这五帧的植被”或“第 2 帧的 mIoU 是多少”，提问中的帧号沿用数据集的零起始编号。

在侧栏「连续实例分析」选择定位扫描和类别，或沿用已选实例。实例 ID 留空时，使用当前扫描中最近标注点水平距离最小的实例。选择 A、B 后点击「对比并定位最大差异」，也可以直接问“锁定扫描号 000014 最近的车，往后看 20 帧，对比 Baseline 和 RangeProto，跳到召回率差异最大的帧”。“窗口第 15 帧”指当前窗口从 1 数的第 15 个画面。后续 20 帧另含定位帧，最多显示 21 帧，到序列末尾自动截短。

每帧的分母是同一实例、同一语义类别的全部原始标注点。时间轴下方显示 A、B 的逐帧召回率。点击曲线或帧卡可切换画面。绿色点表示 A 错而 B 对，橙色点表示 A 对而 B 错，其余实例点为黄色，背景为灰色。默认定位两模型召回率绝对差最大的扫描，并列时定位最早的一帧。目标未出现、缺少标注或预测时显示对应状态，缺测的召回率在曲线上留空。可以继续问“这辆车在哪几帧有新增漏分”或“跳到扫描号 000019”。

默认只读数据目录 `/media/zcc/PHILIPS1/data/datasat/SemanticKITTI`，可用 `SEMANTICKITTI_ROOT` 指向包含 `dataset/sequences`、`sequences` 的目录或序列根目录。序列 `08` 的四套既有预测通过 `assets/semantickitti/predictions/` 下的目录链接读取，各模型目录内使用 `08_000000_pred.npy` 这样的文件名；链接所指向的实验结果需要保留。界面按所选窗口实际存在的预测列出模型。mIoU 先汇总各帧完整有效点的混淆矩阵，再对并集非空的类别取平均；可视化抽样不参与统计。

在 SemanticKITTI 侧栏选择「预测来源 → 本机 GPU 推理」，选取 LitePT-S、SPVCNN 或 PTv3 的 Baseline / RangeProto，点击「运行分割」或「运行所选帧分割」。程序使用所选权重和验证预处理做单视图推理，按原始点序还原 19 类标签。长窗口按最多 16 帧分批推理，每批共用一次模型加载并显示进度；重复选择同一模型和扫描时复用 `.cache/semantickitti/` 中的结果。标签只用于显示真值和评估，推理也可用于没有标注的扫描。

在 SemanticKITTI 预测视图的「高亮方式」中选择错分、漏分、误检或指定错分方向。漏分按真值筛选，误检按预测筛选；多个类别的相关错分按点去重。可选整个窗口或指定帧，展开「误分去向」查看真值、预测及点数。助手也能执行同一操作，例如“高亮这 100 帧里自行车的漏分点，告诉我它们被预测成了什么”。

### 保存实例，换权重复测

在连续实例对比的点云下点击「保存当前案例」，或告诉 Agent“保存这辆车的案例”。案例存在项目的 `cases/semantickitti/`，保留序列、原始扫描列表、类别、实例 ID、两个模型名称，以及每个实例点在两个模型下的原始预测。关闭页面后，在「已保存案例与复测」中按实例和帧段重新打开，或让 Agent 查询案例库。打开案例后的浏览器地址可用于再次打开原始快照。

选择保存时的 A 或 B 作为旧模型，选择复测模型并点击「复测并高亮」。也可以问“用 PTv3 RangeProto epoch 54 的归档预测复测序列 08 的这辆车，对照保存时的 B”。绿色是旧模型漏分、此次修复的点，橙色是新增漏分。默认定位新增漏分最多的扫描，数量相同时优先定位修复最多的扫描。修复率为修复点数除以同一批可比扫描的旧漏分点数。每个原始扫描的点独立计数，缺失预测的扫描从分母中排除。

接入同架构的 19 类新权重时，在 `assets/semantickitti/retest_weights/<配置模板名>/` 下放置 `<实验名>_epoch<实际轮次>.pth`。模板名对应 `assets/semantickitti/configs/` 内现有文件的文件名，去掉 `.py`。例如 LitePT-S RangeProto 第 60 轮可放在 `assets/semantickitti/retest_weights/litept-s_rangeproto_epoch051/my_run_epoch060.pth`。刷新页面后选择该本机权重即可推理；权重内容变化会触发重新计算。归档预测与本机单视图推理在结果中分别标明。

## 浏览真实语义分割标注

在侧栏选择 **nuScenes 实景**、驾驶场景和关键帧。点云支持旋转和缩放，可切换逐点语义真值与原始反射强度。点击语义图例可隐藏类别，双击可单独查看该类。下方统计按完整关键帧计算。程序使用训练工程 NuScenesDataset 的映射，将原始 32 个标签转换为训练 ID 0–15，忽略标签 -1 单列。占比和误分统计均以有效标注点为分母。

默认数据根目录为 `/media/zcc/PHILIPS1/data/datasat/nuscenes`，可通过 `.env` 中的 `NUSCENES_ROOT` 修改。程序只读 `v1.0-trainval` 元数据、`samples/LIDAR_TOP` 关键帧及对应的 `lidarseg` 标签。首次访问时按 token 构建索引，同一服务进程内后续切帧复用。每次读取均检查点数和标签数；图中保留雷达传感器坐标。

## 对比训练模型的预测

选择 **nuScenes 实景 → 验证集预测对比**，选择模型、验证场景和帧，再切换真值、预测或误分点。误分点按真值着色，悬停可查看预测类别。结果取自本项目保存的 10 视图验证输出，按同一 LiDAR token 加载，检查长度及训练 ID。点云始终从原始关键帧读取。

项目内 `assets/nuscenes/` 下的 `checkpoints/`、`configs/` 和 `predictions/` 分别保存权重、单帧推理配置和十视图逐帧预测。推理源码位于 `vendor/litept/`，GPU 依赖复用本机 litept 环境。网页通过 `validation_predictions.py` 登记各验证输出目录，可以直接复查已完成的模型结果。

## 选择本机 GPU 分割模型

选择 **nuScenes 实景 → 本机 GPU 推理**，在「分割模型」中选择 LitePT-S、SPVCNN 或 PTv3 的 Baseline 或 RangeProto，再选择场景和关键帧并点击 **运行分割**。完成后，页面会显示模型预测，你可以切换语义真值和误分点。已有缓存的帧直接显示结果。每个新帧会启动独立 GPU 进程，结束后释放模型显存。

本机使用原 litept 环境，从所选权重及配套配置生成 16 类单视图预测，并还原到原始点序。单帧、连续帧和本机双模型对比共用按权重和输入区分的缓存，位于 `.cache/single_view/`。

## 定位逐类误分点

在本机 GPU 或验证集预测视图中，将「点云着色」切换到「误分点」。右侧表格按点数列出真值与预测的有向类别对。选中一行，点云中对应点会高亮，其余有效点变淡。取消选择可恢复全部误分点。展开「16 × 16 混淆矩阵」可查看所有计数：行是真值，列是预测，对角线是正确点，所有非对角元素之和是本帧误分点总数。忽略标签不参与统计。

## 用对话定位真实帧的误分

在「验证集预测对比」或「本机 GPU 推理」选择已生成预测的单帧。右侧「DriveAgent-3D」绑定场景、关键帧、模型和推理协议。在项目 `.env` 设置 `OPENAI_API_KEY` 后重启服务，可输入“把最常见的误分标出来”，再追问“那第二种呢？”。助手查询当前帧的误分排行，按真值和预测类别选择表格行并更新点云。切换到另一帧或另一模型时，对话从新上下文开始。

未配置密钥时，可点击「高亮第一种」和「高亮第二种」直接运行同一组本地工具。展开「工具执行日志」可查看真实的参数、统计结果和帧标识。联网对话发送对话文本、帧与模型标识和工具统计，原始点云和权重保留在本机。

## 拼接连续关键帧

在 nuScenes 侧栏将「展示方式」切换为「连续多帧」，选择起始关键帧及拼接数量（默认 5 帧，最多到本场景末帧）。每帧使用雷达外参和采集时刻的自车位姿对齐到起始帧自车坐标系。回放默认 BEV 俯视，支持边播放边拖动旋转、Shift 拖动平移和滚轮缩放。「复位 BEV」恢复初始相机。默认累积静态类别，只保留当前帧的车辆、行人等可移动类别点。选择「全部点累积」可以查看所有历史观测。在「跟踪轨迹来源」可选原始标注、模型预测、标注与预测或关闭。默认使用 nuScenes 实例编号关联原始标注，青绿色 G 编号显示所选窗口内的真实标注轨迹。T 编号表示 CenterPoint 预测轨迹。预测置信度筛选仅作用于模型结果。

支持 16 类语义真值和原始反射强度；预测模式读取每帧自己的结果。本机 GPU 模式可按按钮补算缺少的帧。显示预算为约 20 万个点，较长窗口会对各帧等额抽样显示，原始点数和实际绘制点数见图上方。

## 多场景连播

在语义分割的「展示方式」或检测的「检测范围」中选择「多场景连播」。先选起始场景，再按播放顺序添加后续场景。默认播放各场景全部关键帧，可展开「各场景帧范围」裁剪。播放器中的场景菜单可直接跳段，时间轴可在整段内拖动。各段保留原始帧号与采样节奏。切段时跳过采集空档、清除上一段的累积点云并重新跟踪；同一采集日志共享位姿参考，不同日志分别使用局部坐标系。

## 询问连续帧中的误分比例

在「验证集预测对比」或「本机 GPU 推理」选择「连续多帧」并设定起始帧与帧数，本机推理可按侧栏按钮补算缺少的预测。所有帧预测就绪后，在「DriveAgent-3D」输入“哪一帧把人行道错分成地形的比例最高？”。工具以每帧完整标注中真实人行道点数为分母，以其中预测为地形的点数为分子，忽略点不参与统计。分母为零的帧无比例；并列时列出所有最高帧，默认高亮最早的一帧。

时间轴定位到目标帧，拼接视图用橙色标出该帧全部匹配点。展开「逐帧比例」可核对分子、分母与百分比；点击「退出高亮」恢复常规播放。

## 比较两个分割模型

选择「nuScenes 实景 → 双模型对比」，再选预测来源、参考模型 A、对比模型 B 和验证帧。归档模式只列出已接入 10 视图预测的模型和两个模型共有的帧。本机单视图模式可任选两套已部署权重，点击「运行所选模型分割」补齐本帧预测。绿色表示 A 错而 B 对，橙色表示 A 对而 B 错。助手支持查询纠正点、新增误分和两个模型的 mIoU。

在「双模型对比」选择「连续多帧」、起始验证帧和窗口长度（默认 5 帧）。可以先问“这 5 帧整体的 mIoU 各是多少？”，再问“哪一帧把人行道错分成地形的点纠正比例最高？”。两个模型各自累计窗口混淆矩阵。纠正率的分母是 A 将人行道预测为地形的点数，分子是其中 B 预测为人行道的点数。页面跳到比例最高的帧并高亮原始点，分母为零的帧不参与排名，并列时定位最早一帧。

各感知任务页面的 DriveAgent-3D 对话框可直接使用所选语言模型。「全部标注帧」和 GPU 尚未推理的单帧也提供对话框，可输入“高亮自车前方 20 米内的人行道”。前方按标定后的车头方向，范围按自车中心的水平半径。默认使用当前语义图层，也可明确指定真值或已有的模型预测。

## 运行 nuScenes 3D 目标检测

在「3D 目标检测」或「联合感知」的侧栏选择检测模型、场景和关键帧。CenterPoint 使用 LiDAR，BEVFusion 同时读取 LiDAR 和该关键帧的六路原始相机图像。两个模型都输出 nuScenes 的 10 类预测框。可以在同一帧切换模型，打开原始标注框，按置信度、类别筛选，或让 Agent 高亮前方最近的预测车辆。[打开 BEVFusion 联合视图](http://127.0.0.1:8501/?dataset=nuscenes&task=fusion&detector=BEVFusion)

在「3D 目标检测」中可以同时选中多个模型。页面按置信度从高到低，将每个预测框与同类、水平中心距离小于所设半径的最近未匹配标注框配对。可以查看当前帧或窗口的匹配、误检、漏检，或让 Agent 高亮某个模型独有的检出。窗口统计仅纳入所有所选模型均就绪的帧。可在「定位目标」中多选框，查询距离和置信度。[打开第 25 帧双模型对比](http://127.0.0.1:8501/?dataset=nuscenes&task=detection&detectors=CenterPoint,BEVFusion&scene=scene-0001&frame=25)

BEVFusion 采用 MMDetection3D v1.4.0 的 Swin-T 激光雷达与相机融合配置，权重位于 `assets/bevfusion/`。推理时按各传感器采样时刻的自车位姿和相机标定对齐，逐帧结果单独缓存在 `.cache/bevfusion/predictions/`。场景问答可以选择对应模型作为空间问答依据。[官方模型与配置](https://github.com/open-mmlab/mmdetection3d/tree/v1.4.0/projects/BEVFusion)

连续检测时，在「检测范围」选择「连续多帧」，选好起始帧和窗口长度后补算缺少的预测。点云、预测框和标注框均对齐到起始帧自车坐标系。图内可播放、暂停、调速和拖动时间轴。暂停时会同步侧栏分析关键帧及助手上下文。相邻帧的点云按时间渐变，同一轨迹的预测框在相邻观测之间插值显示。系统按检测类别、位置、速度估计及尺寸进行逐帧关联。窗口内的 T 编号与颜色用于识别预测轨迹，遮挡或漏检可能导致重新编号。

检测使用 MMDetection3D 1.4.0 的 nuScenes VoxelNet CenterPoint（0.075 m，circle NMS）。模型读取当前 LiDAR 和同一场景最多 9 个历史扫描，按位姿对齐；场景首帧依照官方推理管线进行空历史填充。十类预测独立生成。人工框由全局坐标转换到当前帧的自车坐标；页面的分数阈值只作用于预测。逐帧结果及检测专用元数据索引缓存于 `.cache/centerpoint/`。

模型结构和权重在 `assets/centerpoint/`。GPU 工作进程复用本机 `rtpseg` 的 Python 3.8、Torch 2.0.1+cu118 环境，通过 `.runtime/centerpoint/` 加载项目私有的 MMDetection3D 1.4.0、MMCV 2.1.0 和 lyft-dataset-sdk 0.0.8。权重 SHA-256 为 `04cb3a3b959ddaf00edbfc1b7cebde2b16c7821358d6b8ef6ca59d144d19d268`。模型出处见 [OpenMMLab 官方配置与权重清单](https://github.com/open-mmlab/mmdetection3d/blob/v1.4.0/configs/centerpoint/metafile.yml)。

## 在本机启动

从项目根目录启动。首次运行先按[环境与验收](#环境与验收)创建虚拟环境，复制 `.env.example` 为 `.env` 并设置所用数据集的路径。已有 `.env` 时保留本机配置。

```bash
source .venv/bin/activate
python -m streamlit run app.py --server.address 127.0.0.1
```

浏览器打开终端中显示的本地地址，默认端口 8501。

## 启用 Agent 对话

侧栏「对话模型（OpenAI API）」从当前 API 项目的模型目录读取可用于工具对话的模型。输入模型名可以筛选，点击「刷新模型列表」可重新查询。默认选择项目配置的 `OPENAI_MODEL`（如可用）。切换后本会话的下一条提问使用所选模型，也可以继续追问同一帧。

在单帧视图中可以问“这帧 mIoU 和 sidewalk 的 IoU 各是多少？”，也可以在双模型视图中问“Baseline 和 RangeProto 的 mIoU 相差多少个百分点？”。连续帧视图支持查询逐帧 mIoU，以及先累计整个窗口的混淆矩阵再计算的窗口 mIoU。三种视图均使用全部有效标注点，16 个训练类中并集大于零的类别参与平均。工具日志可核对各类别的交集点数、并集点数和 IoU。

复制 `.env.example` 为 `.env`，在本机填入自己的 `OPENAI_API_KEY`，将 `OPENAI_MODEL` 设为账户可用且支持 Responses API 函数调用的模型，然后重启应用。环境变量也可直接提供这两项配置。API 服务按账户规则计费。

官方参考见 [API 快速入门](https://developers.openai.com/api/docs/quickstart) 和 [Agents SDK 函数工具](https://openai.github.io/openai-agents-python/tools/)。

## nuScenes 单目标跟踪

[打开 TrackAny3D 跟踪页](http://127.0.0.1:8501/?task=tracking)。在侧栏或首帧俯视图上选择一辆车，回放按实际时间显示标注轨迹 G1 和 TrackAny3D 轨迹 T1。首帧使用标注框初始化，后续模型只读取点云和位姿。三维中心误差以米计，仅统计有同一实例标注的后续帧。通用智能体可以查询所选车辆的逐帧位置、平均误差和最大误差帧。

官方代码位于 `vendor/trackany3d`，提交为 `2f01dc84f7611706cf912473f4b0be08127b9463`。[官方权重](https://github.com/sallymmx/TrackAny3D#results)保存在 `assets/trackany3d/`。本机使用 litept 的 Python 和 CUDA，推理适配层从官方源码生成。重建适配层可执行 `.venv/bin/python -B -m drive_agent_3d.prepare_trackany_runtime`。推理使用官方跟踪循环和网络参数，本机的点采样和近邻算子由 PyTorch 实现。预测缓存位于 `.cache/trackany3d/predictions/`，未缓存的车辆可在页面点击「运行 TrackAny3D」。

## nuScenes 语义占用

打开 [OCC 占用预测](http://127.0.0.1:8501/?task=occ)，选择场景、原始标注、LiDAR baseline 或 LiDAR CONet。单帧可以拖动查看立体结构。连续多帧可选择起始帧和窗口长度，按时间轴播放，在首帧自车坐标系中查看逐帧变化。类别筛选适用于三种来源。

模型使用 OpenOccupancy 官方 LiDAR 权重、当前点云和至多 10 次历史扫描，预测当前关键帧的 512 × 512 × 40 网格。原始体素边长为 0.2 m。默认以 0.4 m 显示，按块内非空体素的多数类别着色。长窗口会按页面显示的实际边长进一步合并，以控制浏览器显存。显示精度和类别筛选均作用于可视化。

通过 `NUSCENES_ROOT` 可设置数据根目录。页面读取其下的 `nuScenes-Occupancy/` 和 `openoccupancy_assets/checkpoints/`。本机使用 CenterPoint 已安装的 GPU 运行环境，通过 `.venv/bin/python -m drive_agent_3d.prepare_occupancy_runtime` 准备项目内的 OpenOccupancy 层。未缓存的窗口可点击「运行」进行 GPU 推理，结果存入项目的 `.cache/openoccupancy/predictions/`。

## 工程结构与命名

| 路径 | 职责 |
| --- | --- |
| `app.py` | 本机网页入口、会话状态和页面刷新 |
| `drive_agent_3d/nuscenes_lidarseg.py` | 关联标注、按时间索引和读取关键帧 |
| `drive_agent_3d/lidarseg_view.py` | 实景语义着色、反射强度与逐类统计 |
| `drive_agent_3d/demo_scene.py` | 合成点云、场景物体和图层名称 |
| `drive_agent_3d/scene_tools.py` | 切换图层、定位目标、记录工具执行结果 |
| `drive_agent_3d/scene_agent.py` | 将场景工具注册到 Agent，执行一次对话 |
| `drive_agent_3d/scene_plot.py` | 从同一帧数据生成三个交互图层 |
| `docs/` | 开发与学习文档 |
| `tests/` | 可重复执行的验收检查 |
| `.vscode/launch.json` | 本项目的 VS Code 调试入口 |

项目根目录沿用 **DriveAgent-3D**。Python 导入包名为 **drive_agent_3d**。业务目录、模块、函数和变量统一用英文小写蛇形命名，如 `scene_tools.py` 和 `highlight_nearest`。类用 `PascalCase`，常量用 `UPPER_SNAKE_CASE`，测试模块用 `test_<模块名>.py`。保留 `README.md`、`.env.example` 等生态通用名称。按实际功能添加模块目录。

## 环境与验收

本次核查使用 Linux、Python 3.13 和独立的 `.venv`。点云边界计算需要支持 C++17 的 g++，导出 PDF 需要 Pango 和可用的中英文字体（如 Noto Sans CJK）。在仓库根目录执行以下命令。

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

仓库只包含项目源码、依赖版本、配置模板和文档。点云、标注、模型权重、归档预测、评测索引、导出文件、服务凭据和个人案例保留在工作站。第三方跟踪、占用及未来预测依赖按提交版本固定，需要这些功能时运行 `git submodule update --init --recursive`。GPU 推理还需相应的模型文件、CUDA 扩展与独立环境。克隆项目不会自动启动公网服务。

配置 `NUSCENES_ROOT`、`SEMANTICKITTI_ROOT`、`WAYMO_ROOT` 和需要的预测目录后，按[评测说明](docs/segmentation-audit.md)建立索引。已建立索引的机器可执行 `.venv/bin/python -m tools.check_archive --samples 9` 复核三套数据，也可加 `--dataset semantickitti` 限定数据集。

第一次跟代码可从 [场景工具调用](docs/first_tool_call.md) 开始。

在「语义分割 → 连续实例退化诊断」中选择一个或多个 nuScenes 场景、参考模型 A 和对比模型 B，可按前方距离和连续关键帧数检索行人、自行车的召回率下降片段。选择案例后，橙红点表示同一实例上 A 分对而 B 分错的原始点。「从片段开头播放」回放最差帧及相邻前后两帧，在场景边缘自动截短。通用助手支持按相同筛选条件搜索、指定名次和播放。[打开实例诊断页](http://127.0.0.1:8501/?dataset=nuscenes&task=segmentation&view=instance-cases)
