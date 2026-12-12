"""Image-grounded nuScenes questions, kept separate from the benchmark answer key."""
import base64
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sqlite3
from typing import Literal

from agents import Agent, ToolOutputImage, ToolOutputText, function_tool
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
import numpy as np
from pydantic import BaseModel, Field

from . import APP_NAME
from .detection_agent import Direction, matching_boxes
from .detection_data import detection_index, scan_data
from .detection_inference import ego_predictions, prediction_path
from .nuscenes_lidarseg import DEFAULT_ROOT
from .object_tracking import associate_window
from .qa_data import CAMERAS, cameras_for, jpeg, question_index

Camera = Literal["CAM_FRONT_LEFT","CAM_FRONT","CAM_FRONT_RIGHT","CAM_BACK_LEFT","CAM_BACK","CAM_BACK_RIGHT"]


def image_url(path):
    return "data:image/jpeg;base64," + base64.b64encode(jpeg(path)).decode("ascii")


def frame_sample(db, scene, frame):
    row = db.execute("SELECT sample FROM frames WHERE scene=? AND frame=?", (scene,frame)).fetchone()
    if row is None:
        raise ValueError("找不到该场景或关键帧。")
    return row[0]


@function_tool
async def inspect_nuscenes_cameras(scene: str, frame: int, cameras: list[Camera]):
    """Inspect named camera images from one real keyframe. Use the current scene/frame for visual questions.
    FRONT_LEFT means front left relative to the ego vehicle. Specify up to six distinct views.
    """
    root = Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT)
    try:
        with closing(sqlite3.connect(question_index(root))) as db:
            files = cameras_for(db,root,frame_sample(db,scene,frame))
        result = []
        for name in dict.fromkeys(cameras):
            if name not in files:
                return {"error": f"{name} 相机缺失"}
            result.extend([ToolOutputText(text=f"{scene} 第 {frame} 帧 {name}（{CAMERAS[name]}）"),
                           ToolOutputImage(image_url=image_url(files[name]))])
        return result or {"error":"请选择相机。"}
    except (KeyError, ValueError, OSError, sqlite3.Error) as exc:
        return {"error":str(exc)}


@function_tool
async def list_nuscenes_questions(scene: str, frame: int) -> dict:
    """List official NuScenes-QA questions for a scene/frame without revealing reference answers."""
    root = Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT)
    try:
        with closing(sqlite3.connect(question_index(root))) as db:
            token = frame_sample(db,scene,frame)
            rows = db.execute("SELECT split,question FROM questions WHERE sample=? ORDER BY id",(token,)).fetchall()
        return dict(scene=scene,frame=frame,questions=[dict(split=s,question=q) for s,q in rows])
    except (OSError,ValueError,sqlite3.Error) as exc:
        return {"error":str(exc)}


async def answer_visual_question(question, files, model):
    """Isolated visual-only evaluation. No chat history, tools, annotations or reference answers."""
    from .public_site import public_site
    if public_site():
        raise ValueError("原始相机图像评测在个人工作台提供。")
    if set(files) != set(CAMERAS):
        raise ValueError("该帧缺少相机，无法执行六视图评测。")
    content = [{"type":"input_text","text":question}]
    for name in CAMERAS:
        content.extend([{"type":"input_text","text":name},
                        {"type":"input_image","image_url":image_url(files[name])}])
    proxy = os.getenv("DRIVEAGENT_OPENAI_PROXY")
    transport = DefaultAsyncHttpxClient(proxy=proxy) if proxy else None
    async with AsyncOpenAI(http_client=transport, timeout=90, max_retries=0) as client:
        result = await client.responses.create(
            model=model, store=False, input=[{"role":"user","content":content}],
            instructions="Answer the nuScenes driving-scene question using only these six named camera images. Directions are relative to the ego vehicle unless the question specifies another object. Return only a short English answer: yes/no, a number in digits, a category, an attribute or a spatial relation. Do not explain.")
        if result.status != "completed" or not result.output_text.strip():
            raise ValueError("模型未返回完整的文本答案，可重新作答。")
        return result.output_text.strip()


def normalized(answer):
    return " ".join(answer.casefold().strip().rstrip(".!?").split())


def distance_series(root, scene, frame, selected, count, detector="CenterPoint"):
    if not 1 <= count <= 20:
        raise ValueError("后续帧数须为 1–20。")
    with closing(sqlite3.connect(detection_index(root))) as db:
        scans = db.execute("SELECT token,ts,sample FROM scans WHERE scene=? ORDER BY ts LIMIT ? OFFSET ?",
                           (scene,count+1,frame-1)).fetchall()
        positions, observations, poses, times = [], [], [], []
        instance = selected.get("instance_token")
        for offset,(token,ts,sample) in enumerate(scans):
            sweeps,sensor,ego,_ = scan_data(db,root,token,1 if instance else 10)
            if instance:
                row = db.execute("SELECT x,y,z FROM boxes WHERE sample=? AND instance_token=?", (sample,instance)).fetchone()
                center = np.linalg.solve(ego,np.array([*row,1.]))[:2] if row else None
                positions.append(None if center is None else round(math.hypot(*center),2))
            else:
                target = prediction_path(sweeps, detector)
                if not target.exists():
                    raise ValueError(f"第 {frame+offset} 帧尚无 {detector} 缓存，可在检测页运行连续检测。")
                observations.append(ego_predictions(target,sensor))
                poses.append(ego)
                times.append((ts-scans[0][1])/1e6)
        if not instance:
            track = None
            for offset,boxes in enumerate(associate_window(observations,times,[np.linalg.solve(poses[0],p) for p in poses])):
                if offset==0:
                    matches = [i for i,b in enumerate(observations[0]) if b["id"]==selected["id"]]
                    if not matches:
                        raise ValueError("初始预测框匹配失败。")
                    track = boxes[matches[0]]["id"]
                hit = next((b for b in boxes if b["id"]==track),None)
                positions.append(round(math.hypot(*hit["center"][:2]),2) if hit else None)
    return {"scene":scene,"object":selected["id"],"source":"人工标注实例" if instance else f"{detector} 预测框运动关联",
            "frames":[dict(frame=frame+i,distance_m=d) for i,d in enumerate(positions)]}


class BoxRequest(BaseModel):
    category: str | None = None
    direction: Direction = "all"
    radius_m: float | None = None
    nearest_count: int = Field(default=1, ge=-1, description="Number of nearest matches to return. Zero for counts only, -1 for all.")
    highlight: bool = False


@dataclass
class QASceneQuery:
    context: dict
    layers: dict
    selected: list[str]
    selection_started: bool = False

    def query(self, requests, keep_previous=False):
        layer = self.context["box_source"]
        rows = []
        for request in requests:
            row = request.model_dump()
            rows.append(row)
            try:
                matches = matching_boxes(self.layers, layer, request.category, request.direction, request.radius_m)
            except ValueError as exc:
                row["error"] = str(exc)
                continue
            returned = matches if request.nearest_count == -1 else matches[:request.nearest_count]
            row.update(count=len(matches), categories=dict(Counter(b["name"] for _, _, b in matches)),
                       objects=[dict(id=key, category=b["name"], center_ego_m=b["center"],
                                     distance_m=round(distance, 2), score=b.get("score"))
                                for distance, key, b in returned])
            if request.highlight and request.nearest_count != 0:
                if not self.selection_started and not keep_previous:
                    self.selected.clear()
                self.selection_started = True
                self.selected = list(dict.fromkeys([*self.selected, *(key for _, key, _ in returned)]))
        return {"source":layer, "results":rows, "highlighted_ids":self.selected.copy()}

    def selected_boxes(self, object_id=None, category=None):
        visible = {b["id"]:b for boxes in self.layers.values() for b in boxes}
        return [visible[key] for key in self.selected if key in visible
                and (object_id is None or key == object_id)
                and (category is None or visible[key]["name"] == category)]


def build_qa_agent(view, model):
    @function_tool
    async def query_boxes(requests: list[BoxRequest], keep_previous: bool = False) -> dict:
        """Run all requested box queries for this frame together, one entry per category/condition.
        Distances are horizontal metres. To highlight the closest car AND pedestrian, pass two
        entries with highlight=true and nearest_count=1. For the two closest cars use nearest_count=2.
        Set keep_previous when adding to the previous turn's selection. Read-only queries preserve it.
        """
        return view.query(requests, keep_previous)

    @function_tool
    async def inspect_selected_objects(object_id: str | None = None, category: str | None = None,
                                       following_frames: int = 0) -> dict:
        """Read all highlighted boxes or filter them by ID/category. Optionally compare subsequent distances."""
        objects = []
        for box in view.selected_boxes(object_id, category):
            info = {"id":box["id"],"category":box["name"],"center_ego_m":box["center"],
                    "distance_m":round(math.hypot(*box["center"][:2]), 2)}
            if following_frames:
                try:
                    info["trajectory"] = distance_series(Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT),
                                                         view.context["scene"],view.context["frame"],box,following_frames,
                                                         view.context.get("detector","CenterPoint"))
                except (OSError, ValueError, sqlite3.Error) as exc:
                    info["trajectory_error"] = str(exc)
            objects.append(info)
        return {"source":view.context["box_source"],"frame":view.context["frame"],"objects":objects}

    return Agent(name=APP_NAME, model=model, tools=[query_boxes,inspect_selected_objects],
                 instructions=(f"当前场景问答视图 {view.context}。对用户的每个子问题逐项作答。"
                               "数量、方向、距离查 query_boxes；车和行人分别对应 car 和 pedestrian。"
                               "将各类各条件放在一次 requests 中，需要同时标出时每项均设置 highlight=true。"
                               "明确要求追加到上轮时用 keep_previous。依据工具返回的实际结果报告高亮。"
                               "追问已选目标或它们时调用 inspect_selected_objects，可指定类别或 ID；"
                               "比较后续帧时传 following_frames，无需索取实例 ID。"
                               "外观问题用 inspect_nuscenes_cameras 看图后注明摄像头。"))
