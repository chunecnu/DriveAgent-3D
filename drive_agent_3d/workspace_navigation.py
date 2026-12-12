"""Resolve addresses against nuScenes before applying a one-shot UI navigation."""
from contextlib import closing
import sqlite3

from .detection_data import detection_index


def frame_window(frame, radius, count):
    if radius < 0:
        raise ValueError("前后帧数必须大于等于零。")
    return max(1, frame-radius), min(count, frame+radius)


def resolve_navigation(root, workspace, scene, frame, instance, worst, radius, cameras, remembered):
    if worst or radius is not None or (cameras and workspace != "fusion"):
        if workspace != "tracking":
            raise ValueError("跟踪误差、前后帧窗口和同屏相机请使用 tracking 页面。")
    if worst and frame is not None:
        raise ValueError("最大误差帧由实测轨迹确定，请省略固定帧号。")
    if radius is not None and radius < 0:
        raise ValueError("前后帧数不能为负。")
    if instance and workspace not in ("tracking", "qa", "detection"):
        raise ValueError("该页面不支持按实例选择目标。")
    if not scene:
        raise ValueError("请指定 nuScenes 场景。")
    if remembered.get("scene") != scene:
        remembered = {}
    with closing(sqlite3.connect(detection_index(root))) as db:
        rows = db.execute("SELECT token,sample FROM scans WHERE scene=? ORDER BY ts", (scene,)).fetchall()
        if not rows:
            raise ValueError("未找到指定的 nuScenes 场景。")
        number = frame if frame is not None else remembered.get("frame", 3 if workspace == "forecast" else 1)
        if not 1 <= number <= len(rows):
            raise ValueError(f"{scene} 的有效关键帧为 1–{len(rows)}。")
        token, sample = rows[number-1]
        route = dict(workspace=workspace, scene=scene, frame=number)
        if workspace in ("qa", "detection") and instance:
            hits = [(uid, annotation) for uid, annotation in db.execute(
                "SELECT instance_token,id FROM boxes WHERE sample=?", (sample,)) if uid.startswith(instance)]
            if len(hits) != 1:
                raise ValueError("本帧找不到唯一匹配的标注实例。")
            route.update(instance=hits[0][0], annotation=hits[0][1])
    if workspace == "tracking":
        from .trackany_data import candidates, load_scene, run_tracker, compare_track
        frames = load_scene(root, scene)
        chosen = instance or remembered.get("instance")
        if chosen:
            matches = [c["instance"] for c in candidates(frames) if c["instance"].startswith(chosen)]
            if len(matches) != 1:
                raise ValueError("目标必须唯一匹配本场景首帧可跟踪车辆（使用 instance_token）。")
            route["instance"] = matches[0]
        elif worst or radius is not None:
            raise ValueError("请先在跟踪页选择首帧车辆，或提供车辆 instance_token。")
        if worst:
            predictions = run_tracker(frames, route["instance"])
            result = compare_track(frames, route["instance"], predictions)
            if result["worst_frame"] is None:
                raise ValueError("初始化帧之后没有可比较的标注中心。")
            number = result["worst_frame"]
            route.update(frame=number, center_error_3d_m=result["max_error_3d_m"])
        route["first"], route["last"] = (1, len(frames)) if radius is None else frame_window(number, radius, len(frames))
        route["cameras"] = cameras
    elif workspace == "qa":
        from .qa_data import question_index
        with closing(sqlite3.connect(question_index(root))) as db:
            split = db.execute("SELECT split FROM questions JOIN frames USING(sample) WHERE scene=? LIMIT 1",
                               (scene,)).fetchone()
            if split is None:
                raise ValueError("该场景未收入问答页面。")
            route["split"] = split[0]
    elif workspace == "forecast":
        from .forecast_data import window
        window(root, scene, number)  # Here the frame denotes the last observation.
    elif workspace == "segmentation":
        from .lidarseg_view import index_for
        scenes, _ = index_for(root)
        series = scenes.get(scene, [])
        if len(series) < number or series[number-1].token != token:
            raise ValueError("该雷达关键帧缺少匹配的分割标注。")
    elif workspace not in ("detection", "occupancy", "fusion"):
        raise ValueError("该页面没有真实场景帧。")
    return route


def apply_navigation(state, route):
    scene, number = route["scene"], route["frame"]
    target = route["workspace"]
    if target == "fusion":
        state["fusion_scene"] = scene
        state["fusion_start_" + scene] = number
    elif target == "tracking":
        state["trackany_scene"] = scene
        if route.get("instance"):
            state["trackany_car_"+scene] = route["instance"]
        state["trackany_layer"] = "预测与标注"
        state["tracking_destination"] = route
    elif target == "qa":
        split = route["split"]
        state["qa_split"] = split
        state["qa_scene_"+split] = scene
        state["qa_frame_"+scene] = number
        state["qa_mode"] = "自由提问"
        if route.get("annotation"):
            state["qa_evidence"] = "原始标注框"
            state["navigation_box"] = route
    elif target == "detection":
        state["detect_scene"] = scene
        state["detect_scope"] = "单帧"
        state["detect_frame_"+scene] = number
        if route.get("annotation"):
            state["detect_classes"] = []
            state["detect_layers_True"] = "叠加对比"
            state["navigation_box"] = route
    elif target == "segmentation":
        state["seg_scope"] = "全部标注帧"
        state["seg_scene"] = scene
        state["seg_view"] = "单帧"
        state["frame_"+scene] = number
    elif target == "occupancy":
        state.pop("occ_error_focus", None)
        if "voxel_error" in route:
            state["occ_error_focus"] = route["voxel_error"]
            state["occ_source"] = route["voxel_error"]["model"]
            state["occ_classes"] = []
        state["occ_scene"] = scene
        state["occ_mode"] = "单帧"
        state["occ_start_"+scene] = number
    elif target == "forecast":
        state["forecast_scene"] = scene
        state["forecast_anchor"] = number
