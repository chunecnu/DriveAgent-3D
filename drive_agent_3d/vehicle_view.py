"""Vehicle-relative camera presets for metric Plotly scenes."""
import numpy as np
import streamlit as st

from .i18n import ui_choice


VIEW_LABELS = {"orbit": "BEV 俯视", "driver": "第一人称 · 驾驶位", "follow": "第三人称 · 跟车"}


def camera_command():
    return st.session_state.get("agent_camera_commands", {}).get(st.session_state.get("active_workspace"))


def choose_view(widget):
    key = "vehicle_view_" + widget
    command = camera_command()
    if command:
        applied = st.session_state.setdefault("camera_widget_revisions", {})
        if applied.get(key) != command["revision"] or key not in st.session_state:
            st.session_state[key] = VIEW_LABELS[command["mode"]]
            applied[key] = command["revision"]
    return ui_choice(st.selectbox, "三维视角", tuple(VIEW_LABELS.values()), key=key, width=220)


def vehicle_view(figure, mode, ego_pose=None):
    """ego_pose maps nuScenes vehicle coordinates into this figure's data space."""
    pose = np.eye(4) if ego_pose is None else ego_pose
    rotation, origin = pose[:3, :3], pose[:3, 3]

    def xyz(vector):
        return dict(zip("xyz", vector))

    scene = figure.layout.scene
    if mode == "BEV 俯视":
        # Keep target-specific axis limits when the agent focuses an object.
        scene.camera = dict(eye=xyz(rotation[:, 2] * 1.6), center=xyz(np.zeros(3)),
                            up=xyz(rotation[:, 0]), projection=dict(type="orthographic"))
    else:
        # Plotly centres its camera coordinates in the axis box and scales each
        # axis by aspectratio / range. These settings give all axes 1 unit / 40 m.
        spans = np.array([240., 240., 50.])
        for axis, middle, span in zip("xyz", origin, spans):
            scene[axis + "axis"].update(range=[middle-span/2, middle+span/2], autorange=False,
                                        visible=False)
        scene.aspectmode = "manual"
        scene.aspectratio = xyz(spans / 40.)
        driver = mode.startswith("第一")
        eye = np.array([.65, 0, 1.55] if driver else [-9., 0, 5.])
        target = np.array([20., 0, .7] if driver else [6., 0, .7])
        scene.camera = dict(eye=xyz(rotation @ eye / 40.), center=xyz(rotation @ target / 40.),
                            up=xyz(rotation[:, 2]), projection=dict(type="perspective"))
        if not driver:
            # A schematic footprint and nose indicate which vehicle owns the camera.
            outline = np.array([[2.2,0,.25],[1.45,.94,.25],[-2,.94,.25],[-2,-.94,.25],
                                [1.45,-.94,.25],[2.2,0,.25]]) @ rotation.T + origin
            figure.add_scatter3d(x=outline[:,0], y=outline[:,1], z=outline[:,2], mode="lines",
                                 name="自车轮廓", line=dict(color="#e4a92b", width=5), showlegend=False,
                                 hoverinfo="skip")
    scene.uirevision = f"{figure.layout.uirevision}:{mode}"
