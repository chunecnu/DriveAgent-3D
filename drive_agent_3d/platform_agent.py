"""Shared DriveAgent tools available from every workspace."""

import json
from contextlib import closing
from functools import partial
import os
from pathlib import Path
import re
import sqlite3
from typing import Literal

from agents import Agent, function_tool
import numpy as np
import streamlit as st

from . import APP_NAME
from .public_site import public_site
from .qa_agent import inspect_nuscenes_cameras, list_nuscenes_questions
from .detection_data import VERSION, detection_index, scan_data
from .nuscenes_classes import NAMES, RAW_TO_TRAIN
from .nuscenes_lidarseg import DEFAULT_ROOT

Measurement = Literal["segmentation_truth", "detection_truth", "occupancy_truth", "occupancy_baseline", "occupancy_conet"]
Workspace = Literal["fusion", "segmentation", "detection", "occupancy", "tracking", "forecast", "qa"]
PAGES = {"fusion": "联合感知", "segmentation": "语义分割", "detection": "3D 目标检测", "occupancy": "OCC 占用预测", "tracking": "3D 单目标跟踪", "forecast": "4D 占用预测", "qa": "场景问答"}


def scene_counts(root, scene, frame, measurement):
    if frame < 1:
        raise ValueError("场景内帧号从 1 开始。")
    with closing(sqlite3.connect(detection_index(root))) as db:
        row = db.execute("SELECT token,sample FROM scans WHERE scene=? ORDER BY ts LIMIT 1 OFFSET ?",
                         (scene, frame - 1)).fetchone()
        if row is None:
            raise ValueError("该场景或关键帧不存在。")
        token, sample = row
        if measurement == "detection_truth":
            counts = dict(db.execute("SELECT name,count(*) FROM boxes WHERE sample=? GROUP BY name", (sample,)))
            unit = "标注框"
        elif measurement == "segmentation_truth":
            from .lidarseg_view import index_for
            from .nuscenes_lidarseg import read_frame
            scenes, names = index_for(root)
            record = next((item for item in scenes.get(scene, ()) if item.token == token), None)
            if record is None:
                raise ValueError("此关键帧缺少语义标注。")
            _, raw = read_frame(root, record, names)
            labels = RAW_TO_TRAIN[raw]
            counts = dict(zip(NAMES, np.bincount(labels[labels >= 0], minlength=len(NAMES)).tolist()))
            unit = "有效标注点"
        else:
            from .occupancy_view import occupied_cells, scene_tokens
            from .occupancy_inference import cache_path
            truth = measurement == "occupancy_truth"
            if truth:
                metadata = root / VERSION / "scene.json"
                scene_id = scene_tokens(metadata, metadata.stat().st_mtime_ns)[scene]
                path = root / "nuScenes-Occupancy" / ("scene_" + scene_id) / "occupancy" / (token + ".npy")
            else:
                model = {"occupancy_baseline": "LiDAR baseline", "occupancy_conet": "LiDAR CONet"}[measurement]
                scans = scan_data(db, root, token, 11)[0]
                path = cache_path(root, model, token, scans)
                if not path.is_file():
                    raise ValueError(f"{scene} 第 {frame} 帧尚无 {model} 预测，可在 OCC 页运行。")
            _, labels = occupied_cells(path, truth)
            counts = dict(zip(NAMES, np.bincount(labels, minlength=17)[1:].tolist()))
            unit = "原始 0.2 m 语义占用体素"
    return dict(scene=scene, frame=frame, lidar_token=token, source=measurement, unit=unit,
                total=sum(counts.values()), by_class=counts)


@function_tool
async def query_scene_counts(scene: str, frame: int, measurement: Measurement) -> dict:
    """Read full-frame counts by class across workspaces. Frame is one-based within a real nuScenes scene.
    Uses annotation points, annotation boxes or native occupied voxels (GT or a cached model).
    Ignores UI category filters. Does not run inference or change the view.
    """
    try:
        return scene_counts(Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT), scene, frame, measurement)
    except (ValueError, OSError, sqlite3.Error, KeyError) as error:
        return {"error": str(error), "scene": scene, "frame": frame, "source": measurement}


def asks_for_whole_scene(prompt):
    """Resolve an explicit scene scope while preserving requests for frame/window breakdowns."""
    scene = re.search(r"(?:这个|本|该|当前|整[个段]?|全)场景|场景(?:整体|总体|级)|(?:whole|entire) scene", prompt, re.I)
    narrower = re.search(r"帧|窗口|片段|单张|秒|时间段|一半|半段|frame|window|clip|seconds?|\d+\s*[-–~至到]\s*\d+", prompt, re.I)
    return bool(scene and not narrower)


def occupancy_iou_tool(scene_scope):
    @function_tool
    async def query_occupancy_iou(scene: str, model: Literal["LiDAR baseline", "LiDAR CONet"],
                                  first_frame: int | None = None, last_frame: int | None = None) -> dict:
        """Compute pooled voxel mIoU and per-class IoUs on aligned 0.2 m grids across workspaces.
        For a scene omit both frame numbers, even when the UI displays one frame. For one frame give
        first_frame only. For a window give both inclusive frame numbers. No display filters apply.
        A null official 16-class mean means a zero-union class. Label the nonempty-union mean explicitly.
        """
        if scene_scope:
            first_frame = last_frame = None
        from .occupancy_metrics import occupancy_iou
        try:
            return occupancy_iou(Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT), scene, model, first_frame, last_frame)
        except (OSError, ValueError, KeyError, sqlite3.Error) as error:
            return {"error": str(error), "scene": scene, "model": model}
    return query_occupancy_iou


@function_tool
async def query_trackany_trajectory(scene: str, instance: str | None = None, frame: int | None = None) -> dict:
    """List eligible first-frame car IDs or compare one cached TrackAny3D trajectory with its annotations.
    Use the selected instance from the current view (full ID or unique prefix). With frame, return
    world coordinates and 3D center error for that frame. Without frame, return trajectory error summary.
    """
    from .trackany_data import candidates, load_scene, cache_file, read_result, compare_track
    try:
        frames = load_scene(Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT), scene)
        cars = candidates(frames)
        if not instance:
            return {"scene":scene, "first_frame_cars":cars}
        hits = [c["instance"] for c in cars if c["instance"].startswith(instance)]
        if len(hits) != 1:
            return {"error":"请选择唯一的首帧车辆实例。","first_frame_cars":cars}
        key = hits[0]
        path = cache_file(frames, key)
        if not path.is_file():
            return {"scene":scene,"instance":key,"error":"请先在跟踪页运行此车辆的 TrackAny3D 预测。"}
        result = compare_track(frames, key, read_result(path,len(frames)))
        rows = result.pop("frames")
        if frame is not None:
            if not 1 <= frame <= len(rows):
                return {"error":"所选帧超出该场景范围。"}
            result["frame_result"] = rows[frame-1]
        return {"scene":scene, "model":"TrackAny3D", "initialization_frame":1, **result}
    except (OSError, ValueError, KeyError, sqlite3.Error) as error:
        return {"error":str(error), "scene":scene}


@function_tool
async def query_forecast_iou(scene: str, anchor_frame: int) -> dict:
    """Read OccProphet GMO, GSO and foreground mean IoUs at each future time and pooled over four frames.
    anchor_frame is the last observed frame, one-based within the selected validation scene.
    """
    from .forecast_data import metrics
    try:
        return metrics(Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT), scene, anchor_frame)
    except (ValueError, KeyError, OSError) as error:
        return {"error": str(error)}


def navigation_tool(page):
    page = page or {}
    @function_tool
    async def open_workspace(workspace: Workspace, scene: str | None = None, frame: int | None = None,
                             instance: str | None = None, worst_tracking_error: bool = False,
                             surrounding_frames: int | None = None, show_cameras: bool | None = None) -> dict:
        """Open a workspace on request. Use fusion for synchronized cameras, semantic points and detection boxes. Give scene and 1-based frame to navigate precisely.
        instance is a nuScenes instance_token or unique prefix for tracking or an annotation in detection/QA.
        For a selected car's worst tracking error, use tracking and worst_tracking_error=true; omit frame.
        This runs local tracking on a cache miss. For a follow-up around the selected frame, pass the
        number of frames on EACH side in surrounding_frames. Omit scene/frame/instance to reuse the
        active tracking selection. show_cameras displays same-sample images alongside the tracking boxes.
        For OCC voxel errors use query_occupancy_confusions to compute and highlight the result.
        Forecast frame is its last observation. Plain page-only navigation preserves the page's controls.
        """
        from subprocess import TimeoutExpired
        from .workspace_navigation import resolve_navigation
        pending = st.session_state.get("requested_workspace")
        if workspace == "occupancy" and isinstance(pending, dict) and pending.get("voxel_error"):
            hit = pending["voxel_error"]
            if scene in (None, hit["scene"]) and frame in (None, hit["frame"]):
                return {"requested_page": PAGES[workspace], "frame": hit["frame"], "highlight_scheduled": True,
                        "model": hit["model"], "count": hit["count"], "total": hit["total"], "percent": hit["percent"]}
        if (scene is None and frame is None and instance is None and not worst_tracking_error
                and surrounding_frames is None and show_cameras is None):
            st.session_state["requested_workspace"] = workspace
            return {"requested_page": PAGES[workspace]}
        remembered = st.session_state.get("tracking_focus", {})
        page_scene = page.get("scene") or page.get("场景")
        scene = scene or page_scene or remembered.get("scene")
        current = dict(remembered) if remembered.get("scene") == scene else {}
        if scene == page_scene:
            if workspace == "tracking" and page.get("selected_ids") and not page.get("instance") and not instance:
                return {"error": "当前选框没有唯一的标注实例。请选择一个原始标注车框或指定首帧跟踪车辆。"}
            if page.get("instance"):
                current["instance"] = page["instance"]
            if page.get("frame") is not None:
                current["frame"] = page["frame"]
        current["scene"] = scene
        cameras = (current.get("cameras", False) if workspace == "tracking" else False) if show_cameras is None else show_cameras
        if public_site():
            cameras = False
        try:
            route = resolve_navigation(Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT), workspace,
                                       scene, frame, instance, worst_tracking_error, surrounding_frames, cameras, current)
        except (OSError, ValueError, KeyError, RuntimeError, TimeoutExpired, sqlite3.Error) as error:
            return {"error": str(error)}
        st.session_state["requested_workspace"] = route
        return {"requested_page": PAGES[workspace], **route}
    return open_workspace


def camera_tool(page):
    from uuid import uuid4
    from .vehicle_view import VIEW_LABELS

    @function_tool
    async def set_vehicle_view(mode: Literal["driver", "follow", "orbit"]) -> dict:
        """Set the active workspace camera to the ego driver's viewpoint, third-person chase, or BEV.
        Leaves the selected frame, target and spatial/voxel highlights intact.
        For a combined request also call the appropriate object or highlight tool in this turn.
        """
        workspace = page.get("页面") if page else None
        if workspace not in (set(PAGES.values()) | {"SemanticKITTI", "Waymo"}):
            return {"error": "当前页面没有三维视图，请先打开感知任务。"}
        command = {"mode": mode, "revision": uuid4().hex}
        st.session_state.setdefault("agent_camera_commands", {})[workspace] = command
        return {"workspace": workspace, "view": VIEW_LABELS[mode]}

    return set_vehicle_view


def platform_agent(model, page, adapter=None, *, prompt="", reply_lang=None, evidence=None, tables=None):
    from .occupancy_errors import query_occupancy_confusions
    from .semantickitti_case_controls import CASE_GUIDANCE, case_tools, measured_case_reply
    from .seg_eval.agent import GUIDANCE as EVAL_GUIDANCE, agent_tools
    from .seg_eval.audit import agent as audits
    import re
    if page and (page.get("页面") == "分割评测" or page.get("评测模型")):
        motion_guidance = ""
        if page.get("视图") == "motion":
            motion_guidance = (
                "用户正在动态目标分析页。以本轮页面快照中的模型、选中实例和提问画面为准。"
                "查询当前条件下距离、速度和实例点数的交叉分组时用 motion_grid。"
                "若工具提示完整表格将自动展示，只概括重点和支持度，不要重复输出表格，避免截断。"
                "问「这帧」「这个案例」「为什么漏分」「和前后帧有什么不同」时，如果没有随本轮附带的帧证据，调用 segmentation_audit action=motion_frame，"
                "通常让 rank、frame 保持空值，沿用本轮画面。只有明确说最差帧才用 motion_evidence。"
                "指出真值点数、命中点数、主要错类、漏分的空间分布和邻帧变化。缺 errors 时不得假设错类与前帧一致。"
                "横穿候选用相邻观测的 x 前向、y 左向坐标说明两侧越过阈值的帧号，核对横向速度方向和自车转向。"
                "恢复区分 restored 点数恢复、stable 达标起点、confirmed 连续达标确认帧；延时按起点算。"
                "速度组按 point_miss_pct 对比点级漏分率，按 missed 对比数量，unknown 单列不参与已知档排名，保留行为筛选。"
                "将可观察现象与待验证解释分开。只有工具提供遮挡候选等证据才描述，不能断言物理原因或训练缺陷。"
                "问「其他速度区间」「哪个速度段漏得更多」时，如果没有随本轮附带的速度统计，调用 motion_speeds 读取同模型同范围的各速度段，"
                "结合样本量对照漏分数量和召回率。无样本组写无观测。仅要求查询或对照时保持页面筛选及案例不变。"
                "用户明确要求切换筛选或打开案例时才调用 motion 或 motion_open。"
                "先给结论，用紧凑的表格列齐用户要求的数据。避免在表格、图和总结里重复同一组数字。"
                "单帧追问优先用一张小表和简短结论，正文尽量在 300 字内。"
                "需要解释时分开写实测、可能原因和验证办法，每项聚焦一条证据。"
                "只回答本轮问题，不重复上轮全量统计。用户明确要求展开时提供完整细节。"
            )
        if evidence:
            motion_guidance += (
                "下列是服务器按提问时画面读取的本地实测结果，等价于同名工具的输出。"
                "如果这些证据已覆盖问题，直接据此回答，无需重复调用工具。"
                "提问指向别的模型、案例、帧段、未覆盖的字段，或要求操作界面时，调用对应工具。"
                "六档速度统计以它自己的实例帧、点数和评测范围为准。"
                "用帧号明确区分提问时的画面与上轮画面。\n"
                + json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
            )
        return Agent(name=APP_NAME, model=model, tools=audits.tools(page, tables=tables, en=reply_lang == "en"),
                     instructions=f"{audits.GUIDANCE} {motion_guidance} 当前评测上下文 {page}。依据实测证据回答。")
    evaluations = agent_tools(prompt)
    audit_intent = bool(re.search(r"错分影响|动静态错分|错分严重程度|impact analysis|批量评测|分割诊断|分割巡检|seg audit|BC[- ]?\d+|批量导出|案例库|归并.*事件|全漏事件|动态目标|动态案例|motion analysis|motion case|事件分析|事件证据|失效事件|(?:open|find|save) (?:[a-z]+ )*events?|bad\s*case.*挖掘|自动挖掘", prompt, re.I))
    if audit_intent:
        evaluations = [*evaluations, *audits.tools(page or {})]
        EVAL_GUIDANCE += audits.GUIDANCE
    guidance = (adapter.instructions if adapter else "") + CASE_GUIDANCE + EVAL_GUIDANCE
    case_reply = partial(measured_case_reply, lang=reply_lang)
    saved_cases = case_tools(page, prompt)
    if page and page.get("数据源") == "Waymo" and adapter:
        tools = list(adapter.tools) if public_site() else [camera_tool(page), *adapter.tools]
        return Agent(name=APP_NAME, model=model, tools=[*tools, *evaluations],
                     instructions=f"{adapter.instructions}{EVAL_GUIDANCE} 通用问题可直接回答。按工具返回的实际范围和数量报告。当前上下文 {page}")
    if page and page.get("数据源") == "SemanticKITTI" and adapter:
        from .seg_eval import single_agent
        if single_agent.intent(prompt) and not audit_intent:
            return Agent(name=APP_NAME, model=model, tools=[camera_tool(page), *single_agent.TOOLS],
                         instructions=f"使用单模型归档分析。{single_agent.GUIDANCE} 当前上下文 { {k:v for k,v in page.items() if k != '实例对比模型'} }")
        guidance += single_agent.GUIDANCE
        evaluations = [*evaluations, *single_agent.TOOLS]
        def measured_reply(context, results):
            from agents.agent import ToolsToFinalOutputResult
            from .semantickitti_nearest import receipt_text
            if len(results) == 1 and results[0].tool.name == "highlight_semantickitti_nearest_each_scan":
                data = results[0].output
                if isinstance(data, dict) and "segments" in data:
                    return ToolsToFinalOutputResult(is_final_output=True, final_output=receipt_text(data, reply_lang))
            return case_reply(context, results)

        return Agent(name=APP_NAME, model=model, tools=[camera_tool(page), *adapter.tools, *saved_cases, *evaluations],
                     tool_use_behavior=measured_reply,
                     instructions=f"你是 DriveAgent-3D 的通用助手，支持通用问答和切换视角。{guidance} 当前上下文 {page}")
    from .instance_case_agent import instance_case_tool
    camera_tools = [] if public_site() else [inspect_nuscenes_cameras, list_nuscenes_questions]
    camera_guidance = ("公开工作台提供点云、标注和已有预测。场景问答使用这些数据；相机照片只在个人版可用。"
                       if public_site() else "用户询问实际相机画面时用 inspect_nuscenes_cameras，可列出当前帧官方题目 list_nuscenes_questions。场景问答页面为 qa。")
    tools = [instance_case_tool(page), *evaluations, camera_tool(page), query_occupancy_confusions, *camera_tools, query_scene_counts, query_forecast_iou, query_trackany_trajectory, occupancy_iou_tool(asks_for_whole_scene(prompt)), navigation_tool(page), *saved_cases, *(adapter.tools if adapter else [])]
    return Agent(name=APP_NAME, model=model, tools=tools, tool_use_behavior=case_reply, instructions=(
        "nuScenes 需要页面定位或回放分割模型间行人/自行车实例连续召回下降时用 find_instance_recall_drops。采用所选 A/B、前方水平半径和连续帧数，按平均降幅排名。每帧 B 低于 A；无有效点或缺预测打断片段。若要求播放传 play_clip=true，工具负责跳转，不再调用 open_workspace。未给场景且没有页面选择时先问场景。追问另一个排名沿用筛选条件。"
        "你是 DriveAgent-3D 平台的通用 GPT 智能体。直接回答一般知识、编程、研究和方法讨论，也可以协助驾驶感知分析。"
        "用户要求切换观察视角时调用 set_vehicle_view：驾驶位/第一人称为 driver，第三人称/跟车为 follow，鸟瞰为 orbit。"
        "同一指令还要求定位或高亮时，同轮调用当前页面相应的工具；检测最近目标用 query_boxes(highlight_nearest=true)，多个检测模型的漏检、误检和差异高亮用 compare_detection_models（该工具可用时）。"
        "仅切视角的追问只调用视角工具，沿用原目标和高亮。无需重新选车或打开页面。"
        "查询 TrackAny3D 轨迹、误差或最差帧用 query_trackany_trajectory，使用当前选车的 instance。第 1 帧为初始化；均值仅统计有标注的后续帧。点云单目标跟踪可在 tracking 页面查看。"
        "要求展示车辆跟踪的最大误差或同帧相机时，直接调用 open_workspace，workspace=tracking，"
        "worst_tracking_error=true，show_cameras=true。该工具返回实测帧号和误差。前后两帧传 surrounding_frames=2，"
        "沿用当前车辆与帧。一次请求只打开一个目的页，同屏相机无需另切问答页。仅查询数据时不跳页。"
        f"最近跟踪选择为 {st.session_state.get('tracking_focus', {})}。"
        "4D 未来占用预测用 query_forecast_iou，anchor_frame 为最后观测帧。IoU 数值为 0–1，可转换成百分比。"
        f"{camera_guidance}"
        "所有页面共用本会话。按用户意图选择工具，可跨页面查询指定场景和帧。"
        "用户询问功能时同时说明通用问答和实际可用的感知工具。分别说明已有能力和计划中的扩展。"
        "实测数量、指标和界面操作以工具结果为准。区分点、框、体素以及标注和预测。"
        "OCC 的 LiDAR baseline 或 CONet 的 mIoU、mIoUs 或逐类 IoU 调用 query_occupancy_iou。"
        "3D OCC 有向误分、比例、排名、跳转或逐体素高亮用 query_occupancy_confusions，一次传入所需的全部模型和帧。"
        "真值人行道为 sidewalk，预测地形为 terrain；漏占是预测 free，多占是真值 free。"
        "未指定模型而问哪个模型时比较两个。比例分母是该帧全部真实源类体素。问最多个时按 count 排序。"
        "默认定位排名项，工具已安排跳转时请勿再调用 open_workspace。只要数字时 highlight=false。"
        "回复必须给出实测模型、帧、误分数/真值数和百分比。通用切页工具无法创建误分遮罩。"
        "追问第二名或另一个模型时沿用上次 OCC 查询的范围和类别，每次明确传参；无分母、并列和缺帧以返回值为准。"
        f"上次 OCC 误分查询为 {st.session_state.get('occ_error_query', {})}。"
        "用户说这个场景时取整场景；说当前帧或所选窗口时才传相应帧号。统计范围以工具实际返回的首末帧和帧数为准。并集为零时该类 IoU 未定义，交集为零但并集非零时 IoU 为零。16 类均值未定义时明确标注有效类均值及类数。"
        "如数据或工具缺失，说明所需条件。历史消息附带当时的视图，引用过去结果时说明范围。"
        "当前视图为 " + str(page) + "。以下页面说明仅适用于操作该视图或分析其实测数据。 " + guidance
    ))
