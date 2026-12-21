"""Portable dynamic target review. Only the selected focus frame is illustrated."""

import base64, csv, io, json, tempfile
from html import escape
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .motion_evidence import evidence
from .motion import BEHAVIORS, require_access
from .publication import save_publication


def image(clip, local, *, mark_target=False):
    im = Image.new("RGB", (840, 610), "#18262d")
    draw = ImageDraw.Draw(im)
    f = clip["frames"][0]
    row = clip["rows"][f["n"] - clip["rows"][0]["n"]]

    def unpack(pack):
        return (
            np.frombuffer(base64.b64decode(pack["xyz"]), "<i2").reshape(-1, 3)
            * pack["step"]
        )

    obj = unpack(f["target"])
    if local:
        scale = 230 / max(1.4, np.linalg.norm(obj - f["center"], axis=1).max())

        def project(p):
            x, y, z = (p - f["center"]).T
            return np.column_stack(
                (
                    420 + (x * 0.6 - y * 0.8) * scale,
                    305 - (z + 0.18 * (0.8 * x + 0.6 * y)) * scale,
                )
            )

    else:
        scale = min(26, 510 / (abs(row["x"]) + 8), 720 / (abs(row["y"]) + 8))

        def project(p):
            return np.column_stack(
                (
                    420 + (row["y"] / 2 - p[:, 1]) * scale,
                    305 + (row["x"] / 2 - p[:, 0]) * scale,
                )
            )

    bg = unpack(f["background"])
    if local:
        bg = bg[np.linalg.norm(bg[:, :2] - np.array(f["center"][:2]), axis=1) < 12]
    xy = project(bg).astype(int)
    xy = xy[((xy >= 0) & (xy < [840, 610])).all(axis=1)]
    arr = np.array(im)
    arr[xy[:, 1], xy[:, 0]] = [143, 162, 172]
    im = Image.fromarray(arr)
    draw = ImageDraw.Draw(im)
    if not local:
        a, b = project(np.zeros((1, 2)))[0]
        draw.polygon([(a, b - 12), (a + 7, b + 9), (a - 7, b + 9)], fill="white")
        for i, (p, q) in enumerate(zip(f["trail"], f["trail"][1:])):
            if p is not None and q is not None:
                draw.line(
                    project(np.array([p, q])).flatten().tolist(),
                    fill=(
                        "#65dcec" if i + clip["rows"][0]["n"] < row["n"] else "#ffc565"
                    ),
                    width=3,
                )
    for (a, b), label in zip(project(obj), f["pred"]):
        draw.ellipse(
            (a - 2, b - 2, a + 2, b + 2),
            fill="#62dfbd" if label == clip["cls"] else "#ff826b",
        )
    if mark_target and len(obj):
        # Keep sparse targets legible even in the small BEV thumbnails.
        a, b = project(obj).mean(axis=0)
        radius = max(37, np.linalg.norm(project(obj) - (a, b), axis=1).max() + 10)
        draw.ellipse((a - radius, b - radius, a + radius, b + radius), outline="#ff9a73", width=8)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def document(out, e, en=False):
    t = lambda a, b: b if en else a
    spec = out["spec"]
    z = out["summary"]
    title = t("动态目标失效分析", "Dynamic target review")
    pc = lambda v: "—" if v is None else f"{v:.1f}%"
    body = [
        """<!doctype html><meta charset="utf-8"><style>
    @page{size:A4;margin:16mm;@bottom-right{content:counter(page);font-size:10pt}}
    body{font:11pt/1.6 sans-serif;color:#1d3039;margin:auto;max-width:960px;overflow-wrap:anywhere}
    b,h3{color:#146a68} h1{margin:5px 0}p{margin:8px 0}
    img{width:49%;margin-right:1%}section{break-inside:avoid}small{color:#445c66}
    table{width:100%;border-collapse:collapse;font-size:10pt}td,th{border-bottom:1px solid #cbd9db;padding:6px;text-align:left}
    </style>""",
        "<b>DriveAgent-3D</b><h1>" + title + "</h1>",
        escape(f"{spec['dataset']}　/　{spec['model']}　/　{out['query']['category']}"),
        "<p>"
        + t("有效帧", "Valid scans")
        + f" {z['valid']:,}/{z['expected']:,}　"
        + t("实例帧", "Observations")
        + f" {z['observations']:,}　"
        + t("点召回率", "Recall")
        + " "
        + pc(z["recall"])
        + "　"
        + t("低召回片段", "Failures")
        + f" {z['events']:,}</p>",
    ]
    if e:
        clip = evidence(out, e, radius=0)
        f = clip["frames"][0]
        rows = clip["rows"]
        i = e["focus"] - rows[0]["n"]
        v = rows[i]
        body += [
            "<section><h3>"
            + escape(e["scene"] + " · #" + e["uid"])
            + f"　{e['first']}–{e['last']}</h3>",
            '<img alt="BEV" src="'
            + image(clip, False)
            + '"><img alt="Detail" src="'
            + image(clip, True)
            + '">',
            "<small>"
            + t(
                "当前帧 BEV 与局部放大　白色为自车，青蓝为历史轨迹，黄色为后续轨迹。目标红色为漏分，绿色为命中。",
                "BEV and detail. White ego, cyan past, yellow future. Red misses, green hits.",
            )
            + "</small>",
        ]
        hist = " · ".join(escape(k) + f" × {c}" for k, c in f["errors"][:3])
        span = rows[max(i - 1, 0) : i + 2]
        comparison = " → ".join(
            str(a["n"]) + " (" + pc(a["recall"]) + ")" for a in span
        )
        body += [
            "<p>"
            + t("最差帧及相邻观测", "Worst and adjacent observations")
            + "　"
            + comparison
            + "</p>",
            "<p>"
            + t("最差帧", "Worst")
            + f" {v['n']} · {v['distance']:.2f} m　"
            + t("命中", "Hits")
            + f" {v['hits']}/{v['points']}　"
            + t("漏分去向", "Misses")
            + "　"
            + hist
            + "</p>",
        ]
        if len(span) == 3 and all(x["recall"] >= clip["low"] for x in span[::2]):
            note = t(
                "前后帧都达标。优先对照三帧的主预测类别与目标轮廓，核实短时类别跳变。",
                "Both adjacent observations passed. Inspect dominant labels and shape for a transient flip.",
            )
        elif e["frames"] > 1:
            note = t(
                "连续多帧低于阈值。沿轨迹检查点数变化，确认主错类是否持续，并复核实例关联。",
                "Sustained failure. Check point counts, dominant errors and association over the run.",
            )
        else:
            note = t(
                "相邻观测不足以确认瞬时闪烁。需扩大观察范围并复核实例关联。",
                "Insufficient context for a transient flip. Check adjacent observations and track identity.",
            )
        body += [
            "<p>"
            + note
            + "</p><table><tr><th>"
            + t("高度分区", "Height")
            + "</th><th>GT</th><th>FN</th><th>Recall</th></tr>"
        ]
        for k, name in zip(("top", "middle", "bottom"), ("上部", "中部", "下部")):
            a = f["parts"][k]
            body.append(
                f"<tr><td>{t(name,k)}</td><td>{a['gt']}</td><td>{a['missed']}</td><td>{pc(a['recall'])}</td></tr>"
            )
        body.append("</table></section>")
    body += [
        "<p>"
        + t(
            "速度为位姿补偿后的中心位移估计。行为仅为候选。",
            "Speed and behavior are estimates.",
        )
        + " "
        + escape(out["basis"])
        + "</p>",
        "<small>"
        + t("低召回阈值", "Low recall")
        + f" &lt; {spec['rules']['low']}%　"
        + t("稳定帧数", "Stable run")
        + f" {out['query']['stable']}　"
        + t("速度分界 (m/s)", "Speed edges (m/s)")
        + " "
        + " / ".join(f"{v:g}" for v in out["limits"])
        + "　"
        + escape(out["query"]["state"])
        + " · "
        + escape(
            out["query"]["behavior"]
            if en
            else BEHAVIORS.get(out["query"]["behavior"], "全部行为")
        )
        + "</small>",
    ]
    return "".join(body)


def generate(out, e, fmt, en=False):
    require_access(out["spec"]["dataset"])
    if fmt == "JSON":
        return json.dumps(out, ensure_ascii=False, allow_nan=False).encode()
    if fmt == "CSV":
        buf = io.StringIO()
        keys = "scene uid category first last frames span_s focus low_recall errors support state speed distance closing quality wrong_as behaviors score".split()
        writer = csv.writer(buf)
        writer.writerow(["dataset", "model", *keys])
        for item in out["events"]:
            fields = [
                out["spec"]["dataset"],
                out["spec"]["model"],
                *[item[k] for k in keys],
            ]
            writer.writerow(
                [
                    (
                        "'" + v
                        if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                        else v
                    )
                    for v in fields
                ]
            )
        return buf.getvalue().encode("utf-8-sig")
    html = document(out, e, en)
    if fmt == "HTML":
        return html.encode()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "motion.pdf"
        save_publication(path, "pdf", html)
        return path.read_bytes()


def downloads(s, out, e, en):
    import streamlit as st

    with st.expander("Motion report & data" if en else "动态目标报告与数据导出"):
        st.caption(
            "HTML/PDF · selected case. CSV · all runs. JSON · metrics, query and runs."
            if en
            else "HTML / PDF 含当前案例图解，CSV 含全部失效片段，JSON 含筛选条件、分组及全部片段。"
        )
        fmt = st.selectbox(
            "Format" if en else "导出格式",
            ["HTML", "PDF", "CSV", "JSON"],
            key="motion_fmt",
        )
        if st.button("Generate" if en else "生成动态分析报告"):
            s["motion_download"] = (fmt, generate(out, e, fmt, en))
        ready = s.get("motion_download")
        if ready and ready[0] == fmt:
            st.download_button(
                "Download" if en else "下载",
                ready[1],
                "motion-" + out["spec"]["dataset"] + "." + fmt.lower(),
                on_click="ignore",
            )
