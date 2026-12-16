"""Small full-resolution windows sent over the active Streamlit session only."""

from base64 import b64decode, b64encode
from pathlib import Path
import json
import hashlib
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from ... import nuscenes_classes, semantickitti, waymo_data
from ...model_labels import model_label
from ...public_site import public_site
from ...replay_view import quantize_cloud
from .catalog import opened, aligned
from .review import frame_addresses, open_frame
from ...semantic_filter import CHINESE
from .review import view_data, exact_roi, replay_interval, saved_frame, camera_images
from .agent import private

viewer = components.declare_component(
    "seg_audit_viewer", path=str(Path(__file__).with_name("player"))
)
DEFAULT_COLORS = ("#8b969f", "#ef5952", "#ff9c41", "#4abe83", "#bf83ff")


def rgb(v):
    return list(bytes.fromhex(v.lstrip("#")))


def packet(data, region=None, mask=None, case=None, kind=None):
    f, xyz, gt, pred, ego, world = data
    pts = xyz @ ego[:3, :3].T + ego[:3, 3]
    status = np.zeros(len(gt), np.uint8)
    if case is None:
        # Three disjoint groups. Ignore IDs are -1 in the archive and 255 on the wire.
        valid = gt >= 0
        mask = valid & (gt != pred)
        status[valid] = 3
        status[mask] = 1
    else:
        if case["kind"] == "object":
            status[region & (gt == pred)] = 3
        status[mask] = 2 if case["kind"] in ("fp", "cell") else (4 if case["kind"] == "pair" else 1)
    if kind is not None:
        fixed, new, both = kind
        status[:] = 0
        status[fixed] = 3
        status[new] = 1
        status[both] = 4
        mask = status > 0
    ids = pts[mask if mask.any() else region] if case is not None else pts[:0]
    center = np.median(ids, axis=0) if len(ids) else np.zeros(3)
    rad = np.percentile(np.linalg.norm(ids - center, axis=1), 97) if len(ids) > 1 else 3
    xyz16, org, step = quantize_cloud(pts)
    # Preserve native order in the payload and all region masks.
    labels = np.column_stack((gt, pred, status)).astype("u1")
    return dict(
        n=f.n,
        time=f.time,
        q=b64encode(xyz16.tobytes()).decode(),
        origin=org.tolist(),
        step=step,
        labels=b64encode(labels.tobytes()).decode(),
        hits=int(mask.sum()),
        center=center.tolist(),
        width=max(7.0, min(120.0, float(rad) * 2.6)),
    )


def render(s, r, c, en):
    ds = r.spec["dataset"]
    m = r.spec["model"]
    tr = lambda a, b: b if en else a
    palette = {
        "semantickitti": semantickitti,
        "waymo": waymo_data,
        "nuscenes": nuscenes_classes,
    }[ds].COLORS
    colors = s.get("colors", DEFAULT_COLORS)
    pad = s.get("pad", 2)
    change = s.get("changes")
    model = change["model"] if change else m
    with opened(ds, model, change.get("revision") if change else r.spec["revision"]) as (db, meta):
        browse = s.get("frame_review")
        whole = browse is not None
        navigation = None
        if whole:
            addresses = frame_addresses(r, db, model)
            if not addresses:
                raise ValueError("No available predictions for this range.")
            anchor = tuple(browse.get("anchor", addresses[0]))
            if anchor not in addresses:
                raise ValueError("Frame outside the current evaluation range.")
            pos = addresses.index(anchor)
            length = min(9, len(addresses))
            offset = max(0, min(pos - length // 2, len(addresses) - length))
            window = addresses[offset : offset + length]
            navigation = {}
            for name, n in addresses:
                navigation.setdefault(name, []).append(n)
            navigation = dict(
                scenes=list(navigation.items()),
                offset=offset,
                total=len(addresses),
                missing=r.info["expected"] - len(addresses),
            )
            initial = pos - offset
            before, after = offset > 0, offset + length < len(addresses)
        else:
            ns, center, left, right = replay_interval(
                db, model, c, pad, s.get("seek"), s.get("window", 9)
            )
            window = [(c["scene"], n) for n in ns]
            initial = ns.index(center)
            before, after = ns[0] > left, ns[-1] < right
        sig = hashlib.sha256(
            json.dumps(
                [
                    ds,
                    meta["revision"],
                    model,
                    c,
                    window,
                    initial,
                    whole,
                    change,
                    colors,
                    s.get("generation", 0),
                    r.spec,
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()[:20]
        cached = st.session_state.get("_audit_packets", {})
        if cached.get("rev") != sig:
            frames = []
            for scene, n in window:
                if whole:
                    data = aligned(db, meta, model, scene, n)
                    frames.append(packet(data))
                    continue
                diff = None
                if change:
                    data = aligned(db, meta, model, c["scene"], n)
                    bad = np.zeros(len(data[2]), bool)
                    area, diff = saved_frame(change, c, data, private()) or (
                        bad,
                        (bad,) * 3,
                    )
                else:
                    data, area, bad = view_data(db, meta, model, c, n)
                frames.append(packet(data, area, bad, c, diff))
            if not whole:
                reference = frames[initial]
                for v in frames:
                    if v["hits"] == 0:
                        v["center"] = reference["center"]
                        v["width"] = reference["width"]
            cached = dict(rev=sig, frames=frames)
            st.session_state["_audit_packets"] = cached
        legend = (
            [
                (tr("新增", "New"), colors[1]),
                (tr("修复", "Fixed"), colors[3]),
                (tr("仍错", "Remaining"), colors[4]),
            ]
            if change
            else [
                (tr("漏分", "Miss"), colors[1]),
                (tr("误报", "FP"), colors[2]),
                (tr("正确", "Hit"), colors[3]),
                (tr("混淆", "Pair"), colors[4]),
            ]
        )
        parked = (browse.get("scene"), browse.get("n")) if whole else (c["scene"], s.get("current"))
        restore = window.index(parked) if parked in window and whole else initial
        value = viewer(
            **cached,
            index=initial,
            restore=restore,
            before=before,
            after=after,
            navigation=navigation,
            hasCase=bool(c),
            caseType=c["kind"] if c else None,
            retest=bool(change) and not whole,
            model=model,
            modelLabel=model_label(model),
            names=list(r.names),
            chinese=list(
                {
                    "nuscenes": CHINESE,
                    "waymo": waymo_data.ZH,
                    "semantickitti": semantickitti.ZH,
                }[ds]
            ),
            resume=s.get("resume", False),
            en=en,
            dark=st.session_state.get("ui_tone") == "dark",
            colors=[rgb(v) for v in colors],
            palette=[rgb(v) for v in palette],
            legend=legend,
            key="audit_player_" + ds,
            default=None,
        )
        # Positions and scene names are resolved on the server, never from client paths.
        idx = value.get("index") if isinstance(value, dict) and value.get("rev") == sig else None
        event = value if type(idx) is int and 0 <= idx < len(window) else {}
        scene, current = window[idx if event else restore]
        if event.get("scope") == "frame" and not whole:
            if (scene, current) in frame_addresses(r, db, model):
                s["current"] = s["seek"] = current
                open_frame(s, scene, current)
                st.rerun()
            else:
                st.info(
                    tr(
                        "当前补帧在评测范围外，请先扩大范围。",
                        "This context scan is outside the evaluation range.",
                    )
                )
        if event.get("scope") == "case" and whole and c:
            s.pop("frame_review", None)
            s.pop("roi", None)
            s["resume"] = False
            st.rerun()
        seek = event.get("seek")
        if type(seek) is int:
            if whole and 0 <= seek < len(addresses):
                open_frame(s, *addresses[seek], resume=bool(event.get("resume")))
                st.rerun()
            if not whole and left <= seek <= right:
                s.update(seek=seek, resume=bool(event.get("resume")))
                s.pop("roi", None)
                st.rerun()
        s["resume"] = False
        if whole:
            browse.update(scene=scene, n=current)
        else:
            s["current"] = current

        roi = event.get("roi")
        if isinstance(roi, str) and 0 < len(roi) < 500000:
            data = aligned(db, meta, model, scene, current)
            raw = b64decode(roi, validate=True)
            if len(raw) == (len(data[2]) + 7) // 8:
                sel = np.unpackbits(np.frombuffer(raw, dtype="uint8"), count=len(data[2])).astype(
                    bool
                )
                s["roi"] = dict(
                    scene=scene,
                    frame=current,
                    **exact_roi(data[2], data[3], r.names, sel),
                )
        elif (s.get("roi", {}).get("scene"), s.get("roi", {}).get("frame")) != (
            scene,
            current,
        ):
            s.pop("roi", None)
        if s.get("roi"):
            v = s["roi"]
            pct = lambda x: "—" if x is None else f"{x:.2f}%"
            with st.expander(
                tr("框选区域", "Selected region")
                + f" · {v['frame']} · {v['points']:,} pts · mIoU {pct(v['miou'])}",
                expanded=True,
            ):
                st.dataframe(
                    [row for row in v["rows"] if row["union"]],
                    width="stretch",
                    hide_index=True,
                    height=171,
                )
        if s.get("cameras") and not public_site() and ds != "waymo":
            if whole:
                data = aligned(db, meta, model, scene, current)
                mask = (data[2] >= 0) & (data[2] != data[3])
            else:
                data, area, mask = view_data(db, meta, model, c, current)
            try:
                views = camera_images(ds, data[0], data[1], mask)
            except (KeyError, ValueError, OSError):
                views = []
            if views:
                for col, (name, count, dt, img) in zip(st.columns(min(3, len(views))), views[:3]):
                    col.image(
                        img,
                        caption=f"{name} · {current} · {count:,} pts · Δt {dt:.3f}s",
                        width="stretch",
                    )
                st.caption(
                    tr(
                        "按当前停帧投影到相机视锥，未做遮挡判断。",
                        "Paused scan projection. Occlusion not tested.",
                    )
                )
            else:
                st.caption(tr("该帧无可用投影。", "No camera projection for this scan."))
