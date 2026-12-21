"""Pair a personal browser with the workstation's Waymo replay."""
import hashlib
import json
import os
import re
from pathlib import Path
import secrets
import sqlite3
import time
from contextlib import closing
from threading import Lock
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener
from weakref import WeakValueDictionary

DB = Path(__file__).resolve().parents[1] / ".runtime/public/waymo_devices.sqlite3"
COOKIE = "__Host-drive-waymo"
DEVICE_SECONDS = 30 * 86400
SCAN_PATH = "/device/waymo/scans/"
_WIDGETS = ("waymo_split", "waymo_view", "waymo_source", "waymo_count_requested",
            "waymo_playlist_count_requested")
_PREFIXES = ("waymo_scene_", "waymo_start_", "waymo_following_", "waymo_range_", "waymo_layers_", "waymo_stream_")


def view_state(state):
    # Buttons are one-shot actions and must not be restored as widget values.
    return {
        k: state[k] for k in state
        if (k in _WIDGETS or k.startswith(_PREFIXES))
        and not (k.startswith("waymo_stream_") and k.endswith(("_pick_append", "_pick_replace")))
    }


def _open():
    DB.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(DB)
    db.execute("CREATE TABLE IF NOT EXISTS access (digest TEXT PRIMARY KEY, kind TEXT, expiry INTEGER, view TEXT)")
    return db


def _digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def make_link(origin, state):
    from .public_site import public_site
    if public_site():
        raise PermissionError("Only the workstation can pair a device")
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    with closing(_open()) as db, db:
        db.execute("DELETE FROM access WHERE expiry <= ?", (now,))
        db.execute("INSERT INTO access VALUES (?,?,?,?)",
                   (_digest(token), "link", now + 600, json.dumps(view_state(state) or state.get("_waymo_last_view", {}))))
    return origin.rstrip("/") + "/device/waymo/open#" + token


def redeem(token):
    if len(token) != 43:
        return None
    with closing(_open()) as db, db:
        row = db.execute("DELETE FROM access WHERE digest=? AND kind='link' AND expiry>? RETURNING view",
                         (_digest(token), int(time.time()))).fetchone()
        if not row:
            return None
        cookie = secrets.token_urlsafe(32)
        db.execute("INSERT INTO access VALUES (?,?,?,?)",
                   (_digest(cookie), "device", int(time.time()) + DEVICE_SECONDS, row[0]))
        return cookie


def request_device(cookie):
    """The short code identifies the request. Only its browser holds the secret cookie."""
    now = int(time.time())
    with closing(_open()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM access WHERE expiry<=?", (now,))
        if cookie and len(cookie) == 43:
            digest = _digest(cookie)
            row = db.execute("SELECT kind FROM access WHERE digest=?", (digest,)).fetchone()
            if row and row[0] in ("pending", "device"):
                return cookie, digest[:12].upper(), row[0]
        if db.execute("SELECT COUNT(*) FROM access WHERE kind='pending'").fetchone()[0] >= 128:
            return None
        cookie = secrets.token_urlsafe(32)
        digest = _digest(cookie)
        db.execute("INSERT INTO access VALUES (?, 'pending', ?, '{}')", (digest, now + 600))
        return cookie, digest[:12].upper(), "pending"


def approve_device(code):
    from .public_site import public_site
    if public_site():
        raise PermissionError("Only the workstation can approve a browser")
    code = code.strip().lower()
    if len(code) != 12 or any(ch not in "0123456789abcdef" for ch in code):
        return False
    now = int(time.time())
    with closing(_open()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute("SELECT digest FROM access WHERE kind='pending' AND expiry>? AND substr(digest,1,12)=?",
                          (now, code)).fetchall()
        if len(rows) != 1:
            return False
        db.execute("UPDATE access SET kind='device', expiry=? WHERE digest=?", (now + DEVICE_SECONDS, rows[0][0]))
        return True


def device_view(cookie):
    if not cookie or len(cookie) != 43 or not DB.is_file():
        return None
    with closing(_open()) as db:
        row = db.execute("SELECT view FROM access WHERE digest=? AND kind='device' AND expiry>?",
                         (_digest(cookie), int(time.time()))).fetchone()
    return json.loads(row[0]) if row else None


def _temporary_origin():
    """Use only the local publisher's verified, time-limited HTTPS relay."""
    try:
        data = json.loads((DB.parent / "demo-connection.json").read_bytes())
        now = time.time()
        if (data["issued"] <= now < min(data["until"], data["issued"] + 3600)
                and re.fullmatch(r"https://[a-z0-9-]{4,63}\.app\.lhr\.life", data["origin"])):
            return data["origin"]
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def public_origin():
    origin = os.getenv("DRIVEAGENT_PUBLIC_ORIGIN") or _temporary_origin()
    if not origin:
        opener = build_opener(ProxyHandler({}))
        with opener.open("http://127.0.0.1:4851/api/tunnels", timeout=2) as response:
            tunnels = json.load(response)["tunnels"]
        origin = next((t["public_url"] for t in tunnels if t["public_url"].startswith("https://")), "")
    url = urlsplit(origin)
    if url.scheme != "https" or not url.netloc:
        raise ValueError("Public HTTPS address unavailable")
    return f"https://{url.netloc}"


class ScanPacket:
    def __init__(self, data):
        self.data = data


# Only active Streamlit sessions hold strong references to their window's packets.
_packets = WeakValueDictionary()
_lock = Lock()


def store_packet(data, window):
    key = hashlib.sha256(data).hexdigest()
    with _lock:
        packet = _packets.get(key)
        if packet is None:
            packet = _packets[key] = ScanPacket(data)
        window.append(packet)
    return SCAN_PATH + key


def read_packet(key):
    with _lock:
        packet = _packets.get(key)
    return packet.data if packet is not None else None


def link_controls(panel, en):
    import streamlit as st
    code = panel.text_input("Device code" if en else "设备确认码", max_chars=12, key="waymo_approve_code")
    if panel.button("Allow this device" if en else "允许此设备", disabled=not code.strip(), key="waymo_approve"):
        if approve_device(code):
            panel.success("Connected. Replay will open on that device." if en else "已确认，另一台设备将自动显示点云。")
        else:
            panel.error("Check the code on the other device." if en else "请核对另一台设备当前显示的确认码。")
    if panel.button("Open on my other device" if en else "在我的其他设备打开", key="waymo_make_link"):
        try:
            url = make_link(public_origin(), st.session_state)
        except (OSError, ValueError, sqlite3.Error):
            panel.error("Public address unavailable." if en else "暂时没有取得公网地址，请检查公网入口。")
            return
        panel.code(url, language=None)
        panel.caption("Copy this link to your other browser and open it within 10 minutes. It works once."
                      if en else "复制到另一台电脑或手机，在 10 分钟内打开。每条链接可连接一台设备。")


def _set_workspace(page=None):
    import streamlit as st
    if page is not None:
        st.session_state["waymo_workspace"] = page
    st.query_params["waymo_page"] = st.session_state["waymo_workspace"]


def select_workspace(navigation, en):
    import streamlit as st
    labels = {"replay": "Point cloud replay" if en else "点云回放",
              "evaluation": "Model evaluation" if en else "模型评估",
              "audit": "Segmentation evaluation" if en else "分割评测"}
    initial = st.query_params.get("waymo_page", "replay")
    return navigation.selectbox("Waymo workspace" if en else "Waymo 工作区", list(labels),
                                index=list(labels).index(initial) if initial in labels else 0, format_func=labels.get,
                                key="waymo_workspace", label_visibility="collapsed", on_change=_set_workspace)


def replay_entry(en, *, evaluating):
    """Keep the Layers drawer usable on both Waymo pages without a mounted player."""
    import streamlit as st
    layers = st.sidebar.container(key="seg_layers_waymo_entry")
    if evaluating:
        layers.button("Open point cloud replay" if en else "打开点云回放", key="waymo_to_replay",
                      on_click=_set_workspace, args=("replay",))
        return
    connect = "Connect this browser" if en else "连接此浏览器"
    def start_pairing():
        st.session_state["_waymo_pairing"] = True

    layers.button(connect, width="stretch", on_click=start_pairing, key="waymo_pair_sidebar")
    st.header("Waymo point cloud segmentation" if en else "Waymo 点云语义分割")
    st.write("Connect this browser once to open your personal Waymo replay here."
             if en else "首次使用时连接这台设备，确认后点云将在当前页自动打开。")
    if st.session_state.get("_waymo_pairing"):
        st.html(Path(__file__).with_name("waymo_connect.html").read_text(encoding="utf-8"),
                unsafe_allow_javascript=True)
    else:
        st.button(connect, type="primary", on_click=start_pairing, key="waymo_pair_main")
    st.button("View model evaluation" if en else "查看模型评估", key="waymo_to_evaluation",
              on_click=_set_workspace, args=("evaluation",))
