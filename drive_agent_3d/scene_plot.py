"""从同一组场景坐标构造点云、检测框与语义体素。"""

from itertools import product

import numpy as np
import plotly.graph_objects as go

from .demo_scene import OBJECTS, sample_cloud

COLORS = {"road": "#658596", "car": "#39c4b4", "pedestrian": "#ff935c"}
NAMES = {"road": "路面", "car": "车辆", "pedestrian": "行人"}
CORNERS = np.array(list(product((-0.5, 0.5), repeat=3)))
EDGES = [(i, i ^ bit) for i in range(8) for bit in (1, 2, 4) if i < (i ^ bit)]
# 每个面由四个按边相连的顶点组成。
FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
         (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def add_cloud(fig, points, name, color, size):
    fig.add_scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2],
                      mode="markers", name=name, marker=dict(size=size, color=color))


def add_voxels(fig, points, category):
    # 逐类显示有回波的 0.5 m 体素；相邻类别可共享边界体素。
    edge = 0.5
    cells = np.unique(np.floor(points / edge), axis=0)
    vertices = ((cells[:, None, :] + 0.5 + CORNERS) * edge).reshape(-1, 3)
    faces = [(a, b, c) for a, b, c, d in FACES] + [(a, c, d) for a, b, c, d in FACES]
    triangles = (np.arange(len(cells))[:, None, None] * 8 + np.array(faces)).reshape(-1, 3)
    fig.add_mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                   i=triangles[:, 0], j=triangles[:, 1], k=triangles[:, 2],
                   color=COLORS[category], name=NAMES[category], showlegend=True)


def scene_figure(view, overhead=False):
    points, labels = sample_cloud()
    fig = go.Figure()
    if view.layer == "detection":
        add_cloud(fig, points, "点云", "#819ca8", 1.6)
        for obj in OBJECTS:
            corners = CORNERS * obj.size + obj.center
            line = np.array([p for a, b in EDGES for p in (corners[a], corners[b], [None] * 3)])
            selected = view.selected_id == obj.object_id
            fig.add_scatter3d(x=line[:, 0], y=line[:, 1], z=line[:, 2], mode="lines",
                              name=obj.object_id, line=dict(width=8 if selected else 4,
                              color="#ffe75c" if selected else COLORS[obj.category]))
    else:
        for category, color in COLORS.items():
            subset = points[labels == category]
            if view.layer == "occupancy":
                add_voxels(fig, subset, category)
            else:
                add_cloud(fig, subset, NAMES[category], color, 2)
    add_cloud(fig, np.array([[0, 0, 0]]), "自车原点", "#cf74ff", 6)
    eye = dict(x=0, y=0, z=2.1) if overhead else dict(x=-1.35, y=-1.4, z=0.9)
    up = dict(x=1, y=0, z=0) if overhead else dict(x=0, y=0, z=1)
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="h"), uirevision=str(overhead),
                      scene=dict(aspectmode="data", xaxis_title="前向 x (m)",
                                 yaxis_title="左向 y (m)", zaxis_title="高度 z (m)",
                                 camera=dict(eye=eye, up=up)))
    return fig
