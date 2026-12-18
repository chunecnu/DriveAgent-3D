"""Batch-first impact review inside the split workbench."""

import base64
from html import escape
import streamlit as st
from . import impact, impact_agent, impact_report as pub
from .impact_evidence import examples, read, static_picks
from .review import open_frame


def export_controls(s, d, en, t):
    receipt = impact.key(d["spec"])
    requested = s.pop("impact_pending", None)
    if requested:
        s["impact_format"] = requested
        s["impact_gen"] = s.get("impact_gen", 0) + 1
    with st.container(
        horizontal=True, vertical_alignment="center", key="impact_exports"
    ):
        fmt = st.selectbox(
            t("导出格式", "File type"),
            list(pub.FORMATS),
            index=list(pub.FORMATS).index(s.get("impact_format", "pdf")),
            key="impact_fmt_" + receipt + str(s.get("impact_gen", 0)),
            format_func=lambda k: "CSV · ZIP" if k == "csv" else k.upper(),
            label_visibility="collapsed",
            width=135,
        )
        s["impact_format"] = fmt
        stamp = (receipt, fmt, en)
        pressed = st.button(
            t("生成错分影响报告", "Generate impact report"),
            key="impact_make",
            type="primary",
        )
        if pressed or requested:
            s.pop("impact_file", None)
            with st.spinner(
                t(
                    "正在核验点序、生成证据与分析…",
                    "Verifying scans and preparing findings…",
                )
            ):
                s["impact_file"] = (stamp, pub.export(d, fmt, en))
        packet = s.get("impact_file")
        if packet and packet[0] == stamp:
            ext = "zip" if fmt == "csv" else fmt
            st.download_button(
                t("下载", "Download") + " " + ext.upper(),
                packet[1],
                file_name=f"impact-{d['ds']}-{receipt[:12]}.{ext}",
                mime=pub.FORMATS[fmt],
                on_click="ignore",
                key="impact_get_" + receipt,
            )
    st.caption(
        t(
            "按顶部模型和帧范围分析全部类别，不应用错误案例筛选。CSV 压缩包包含完整专题、片段及静态误判明细。",
            "All classes in the selected archive and scan scope. Case filters do not apply. CSV ZIP includes all topics, episodes and static pairs.",
        )
    )


def show_proof(s, d, en, t):
    picks = examples(d) + static_picks(d)
    chosen = s.get("impact_selection")
    if chosen and chosen not in picks:
        picks.insert(0, chosen)
    if not picks:
        st.info(
            t(
                "当前范围没有匹配的实例或集中环境误判。",
                "No matching episodes or concentrated static errors.",
            )
        )
        return

    def label(i):
        e = picks[i]
        return (
            (
                e["priority"] + " · " + e["category"] + " → " + e["main"]
                if "uid" in e
                else e["gt"] + " → " + e["pred"]
            )
            + "　/　"
            + pub.short(e["scene"])
            + "　/　"
            + str(e.get("focus", e.get("frame")))
        )

    idx = st.selectbox(
        t("代表帧", "Representative scan"),
        list(range(len(picks))),
        index=picks.index(chosen) if chosen in picks else 0,
        format_func=label,
        key="impact_pick_" + impact.key(d["spec"]) + str(s.get("impact_generation", 0)),
    )
    e = picks[idx]
    s["impact_selection"] = e
    x = read(d, e)
    if not x["image"]:
        st.warning(
            t(
                "原始证据暂不可用或点序校验失败，请检查索引。",
                "Source unavailable or point alignment failed.",
            )
        )
        return
    st.image(base64.b64decode(x["image"].split(",", 1)[1]), width="stretch")
    if "uid" in e:
        st.caption(
            t(
                "白色自车朝上 · 橙红为错入环境 · 黄色为参与者间错分 · 青色为正确",
                "Ego faces up · orange to environment · yellow within actors · teal correct",
            )
        )
        st.write(
            f"ID {e['uid']}　/　{e['first']}–{e['last']}　/　{e['focus_errors']:,} / {e['focus_gt']:,} "
            + t("错分点 / 真值点", "errors / GT")
        )
    else:
        st.caption(t("橙色为 30 m 内该方向错点", "Orange marks this pair within 30 m"))
    st.write("　·　".join(f"{a} × {b:,}" for a, b in x["dist"]))
    st.caption(
        t("其中前方带内", "Within the corridor")
        + f"　{x['corridor']:,} / {x['errors']:,}"
    )
    if st.button(t("整帧复核", "Inspect full scan"), key="impact_full"):
        from .agent import route

        open_frame(s, e["scene"], x["n"])
        route(d["ds"], "cases")
        st.rerun()


def render(s, r, en):
    def t(a, b):
        return b if en else a

    progress = st.empty()
    try:
        progress.caption(t("核对预测归档与评测范围…", "Checking archive and scope…"))
        d = impact.current(
            s,
            lambda cat: progress.caption(
                t("归并连续失效片段", "Mining episodes") + " · " + cat
            ),
        )
    finally:
        progress.empty()
    export_controls(s, d, en, t)
    key = impact.key(r.spec)
    panels = {
        "batch": t("批量挖掘", "Batch mining"),
        "tiers": t("复核分级", "Priority"),
        "proof": t("点云证据", "Evidence"),
    }
    panel = st.radio(
        t("错分影响视图", "Impact view"),
        list(panels),
        index=list(panels).index(s.get("impact_panel", "batch")),
        horizontal=True,
        format_func=panels.get,
        label_visibility="collapsed",
        key=f"impact_panel_{key}_{s.get('impact_generation', 0)}",
    )
    s["impact_panel"] = panel
    if panel == "proof":
        show_proof(s, d, en, t)
        return
    if panel == "tiers":
        st.caption(
            t(
                "每段只计最高优先级。分级供复核使用，不能推断碰撞概率。",
                "Each episode counted once at its highest priority. Not a collision probability.",
            )
        )
        for i, rule in enumerate(pub.RULES):
            st.markdown(
                f"**P{i}　{d['tiers'].get('P' + str(i), 0):,}**　 {rule[int(en)]}"
            )
        st.write(
            t("持续门槛", "Duration")
            + "　0.3 / 0.5 / 1 s　 →　"
            + " / ".join(map(str, d["duration"]))
        )
        st.write(
            t("前方半宽", "Half-width")
            + "　1.5 / 2 / 3 m　 →　"
            + " / ".join(map(str, d["width"]))
            + " P0"
        )
        st.caption(
            t(
                "P0 还需自车直行，目标同步位于前方 0–30 m、横向 ±2 m，接近速度 ≥0.5 m/s。转弯及速度未知需另查。",
                "P0 also requires straight driving, x (0,30] m, lateral ±2 m and closing ≥0.5 m/s. Review turns and unknown speeds separately.",
            )
        )
    else:
        cols = st.columns(3)
        for c, z in zip(
            cols,
            [
                (t("低召回片段", "Low recall"), d["total"]["events"]),
                (t("持续失效", "Sustained"), d["sustained"]["events"]),
                (t("关联 ID", "Linked IDs"), d["sustained"]["ids"]),
            ],
        ):
            c.metric(z[0], f"{z[1]:,}")
        st.caption(
            t(
                "连续召回率 ≤50% 归为一段。持续失效要求连续 ≥0.5 秒每帧 ≥10 点且过半分入环境。",
                "Contiguous recall ≤50%. Sustained loss requires ≥10 points and majority to environment per scan for ≥0.5 s.",
            )
        )
        if d["topics"]:
            body = "".join(
                f"""<tr><td>{escape(x["category"])} → {escape(x["main"])}</td><td><div style="height:8px;background:var(--wb-rule,#e1eeee)"><div style="height:8px;background:#28857e;width:{100 * x["ids"] / d["topics"][0]["ids"]}%"></div></div></td><td>{x["events"]}</td><td><b>{x["ids"]}</b></td><td>{x["scenes"]}</td></tr>"""
                for x in d["topics"][:6]
            )
            st.html(
                f"""<style>.da-impact{{width:100%;text-align:right;border-collapse:collapse;font-size:14px}}.da-impact :is(td,th){{border:0;border-bottom:1px solid var(--wb-rule,#dde4e4);padding:9px 6px}}.da-impact :is(th,td):first-child{{text-align:left;overflow-wrap:anywhere}}</style><table class="da-impact"><tr><th>{t("真值 → 整段主错分", "GT → episode mode")}</th><th style="width:20%"></th><th>{t("片段", "Episodes")}</th><th>ID</th><th>{t("场景", "Scenes")}</th></tr>{body}</table>"""
            )
            with st.container(horizontal=True, vertical_alignment="center"):
                k = st.selectbox(
                    t("持续专题", "Topic"),
                    range(1, len(d["topics"]) + 1),
                    format_func=lambda i: f"{i}　{d['topics'][i - 1]['category']} → {d['topics'][i - 1]['main']}",
                    key="impact_topic_" + key,
                    label_visibility="collapsed",
                )
                if st.button(t("定位代表帧", "Open evidence"), key="impact_go"):
                    impact_agent.handle(s, d, "impact_open", None, k, 0, 5, [])
                    st.rerun()
        else:
            st.info(
                t(
                    "当前范围没有持续专题。短时失效和静态错点仍单独统计。",
                    "No sustained topics. Brief episodes and static errors remain in the analysis.",
                )
            )
        st.markdown(
            "**"
            + t(
                "近距环境误判 · 30 m 内同类对 ≥10 点",
                "Near-field errors · ≥10 points per pair within 30 m",
            )
            + "**"
        )
        for g, a in d["static"].items():
            st.write(
                pub.GROUPS[g][int(en)]
                + f"　{a['frames']:,} "
                + t("帧", "scans")
                + f" · {a['scenes']:,} "
                + t("场景", "scenes")
            )
    with st.expander(t("分析结论与复核建议", "Findings and next checks")):
        for a, b in pub.findings(d, en):
            st.markdown("**" + a + "**　" + b)
