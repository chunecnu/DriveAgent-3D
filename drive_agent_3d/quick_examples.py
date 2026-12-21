"""Curated, read-only entry points into the real evaluation workspace.

An example names a track and a failure, never its changeable position in a
ranking. Only a short key crosses the client/server boundary.
"""

from dataclasses import dataclass
from html import escape

import streamlit as st


@dataclass(frozen=True)
class Example:
    dataset: str
    title: tuple[str, str]
    question: tuple[str, str]
    category: str
    scene: str = ""
    uid: str = ""
    focus: int | None = None
    behavior: str = "all"
    tab: str = "motion"

    def matches(self, row):
        return all(row.get(k) == getattr(self, k) for k in ("scene", "uid", "category", "focus"))


SK, NU, WM = "semantickitti", "nuscenes", "waymo"
LABELS = {SK: "SemanticKITTI", NU: "nuScenes", WM: "Waymo"}
# Keep the evaluation weights stable even if the archive selector changes order.
ARCHIVES = {SK: "LitePT-S · RangeProto · epoch 51", NU: "LitePT-S · RangeProto · epoch 140", WM: "RangeProto"}

EXAMPLES = {
    "rider": Example(
        SK, ("骑行者为何被错分为摩托车骑手？", "A rider changes class for one scan"),
        ("这名骑行者在当前帧错成了什么？请查一下前后各一帧，简短列出命中点数和结论。",
         "What was this rider mistaken for? Compare the hit counts with the previous and next scans."),
        "bicyclist", "08", "35", 3120,
    ),
    "pedestrian": Example(
        NU, ("同一行人连续 18 帧漏分", "One pedestrian missed for 18 scans"),
        ("只看当前模型和这名行人。最长连续全漏从哪帧到哪帧？持续多久？当前帧错成了什么，后续是否恢复？",
         "For this model and pedestrian, give the longest full miss, its duration, the current wrong labels and any recovery."),
        "pedestrian", "scene-0931", "5cc27ac5ca6246f69a2f7512a68f8eca", 24,
    ),
    "recovery": Example(
        SK, ("疑似遮挡后，识别何时恢复？", "Recovery after possible occlusion"),
        ("请只查当前行人。疑似遮挡发生在哪一帧？真值点数由多少降到多少？点数恢复和模型稳定恢复之间相差多少秒？",
         "For this pedestrian, when did the point count drop, by how much, and how long after it returned did stable recognition resume?"),
        "person", "08", "38", 2341, "occlusion",
    ),
    "dedup": Example(
        SK, ("把重复片段归并为行人事件", "Merge overlapping pedestrian incidents"),
        ("按当前事件统计，归并前有多少片段，归并后有多少事件？涉及多少行人、覆盖多少漏分点？说明分母和单序列的局限。",
         "Use the current incident summary. Compare source clips, merged events, distinct targets and missed-point coverage. Explain the denominator and the single-sequence limit."),
        "person", tab="events",
    ),
    "impact": Example(
        NU, ("哪些动静态错分应优先复核？", "Prioritize losses to background"),
        ("当前归档有多少低召回片段，其中多少持续错入环境？说明筛选门槛和复核优先级，给出最值得看的专题。",
         "How many low-recall episodes became sustained background losses? Explain the thresholds and suggest a topic to review."),
        "", tab="impact",
    ),
    "approach": Example(
        NU, ("接近自车时，轿车被分成了什么？", "An approaching car changes class"),
        ("这辆车的运动速度和相对接近速度各是多少？当前帧主要错成了什么，能据此认定漏检了整辆车吗？",
         "Distinguish the car's speed from closing speed. Where did its missed points go? Does this establish that the obstacle disappeared?"),
        "car", "scene-1066", "25ed5ef5e9774cfc8748c60d8723b694", 38, "approach",
    ),
    "crossing": Example(
        NU, ("只看到两个点，能确认行人横穿吗？", "Check a possible pedestrian crossing"),
        ("结合当前目标的左右位置和连续轨迹，说明为什么入选横穿候选。列出当前帧目标速度、接近速度和错分去向，区分证据与推测。",
         "What lateral positions and track evidence suggest a crossing? Give speed, closing speed and confusion. Separate observations from hypotheses."),
        "pedestrian", "scene-0016", "86d5470233924662840e72e6925b554d", 14, "cross",
    ),
    "waymo-person": Example(
        WM, ("行人被误判为骑行者", "A pedestrian labeled as a rider"),
        ("查这个行人前后各一帧，列出帧号、标注点、命中和漏分点。当前帧主要错成什么？说明轨迹 ID 的来源。",
         "Compare GT, hits and misses with adjacent scans. What is the main confusion and how was the track ID obtained?"),
        "pedestrian", "segment-5832416115092350434_60_000_80_000_with_camera_labels", "W0074", 27,
    ),
    "waymo-truck": Example(
        WM, ("卡车错入建筑，整段都一样吗？", "Truck or building? Scan vs. episode"),
        ("只读当前专题的代表帧。报出轨迹 ID 和帧号，分别统计这一帧和整段错成建筑的点数与占比，说明哪些结论需要复核。",
         "Identify the track and representative scan. Compare points mistaken for building in the scan and the full episode, and flag limitations."),
        "truck", "segment-4759225533437988401_800_000_820_000_with_camera_labels", "W0003", 3, tab="impact",
    ),
}


# Use Streamlit's own event channel, so opening an example in chat keeps
# the selected GPT, messages and private session case library.
_picker = st.components.v2.component(
    "drive_quick_examples",
    js="""export default function({setTriggerValue}) {
        const open = e => {
            const b = e.target.closest?.('button[data-drive-example]');
            if (!b) return;
            const key = b.dataset.driveExample;
            setTriggerValue('example', key);
            document.querySelector('[data-testid="stMain"]')?.scrollTo(0, 0);
            if (window.parent !== window)
                window.parent.postMessage({type: 'driveagent:example', key}, 'https://chunecnu.github.io');
        };
        document.addEventListener('click', open);
        return () => document.removeEventListener('click', open);
    }""",
)


def selection():
    picked = _picker(key="drive_example_picker", on_example_change=lambda: None).example
    # Consume a deep link once. A later seek, question or filter edit must not reset the view.
    linked = st.query_params.pop("example", None)
    key = picked or linked
    if isinstance(key, str) and key in EXAMPLES:
        return key
    if key is not None:
        st.warning("未找到该快捷实例，请重新选择。 / Unknown example. Choose another.")


def menu(en):
    from .public_site import public_site

    paired = not public_site()
    if not paired:
        from .waymo_device import COOKIE, device_view
        paired = device_view(st.context.cookies.get(COOKIE)) is not None
    note = ("Open a RangeProto example · No GPT call" if en else "打开 RangeProto 实例 · 不调用 GPT")
    items = [f'<small>{note}</small>']
    for key, example in EXAMPLES.items():
        if example.dataset == WM and not paired:
            continue
        label = LABELS[example.dataset]
        if example.focus is not None:
            label += f" · {example.focus:06d}"
        items.append(f'<button type="button" data-drive-example="{key}">'
                     f'<small>{label}</small><b>{escape(example.title[en])}</b></button>')
    if not paired:
        items.append("<small>" + ("Waymo replay requires a paired browser." if en else "Waymo 点云实例需在已配对浏览器打开。") + "</small>")
    return '<div class="example-source" hidden>' + "".join(items) + "</div>"


def active_example(s):
    """Never offer case-specific questions after the user changes the evidence."""
    ex = EXAMPLES.get(s.get("quick_key"))
    if not ex or s.get("spec") != s.get("quick_spec"):
        return None
    if ex.tab == "events" and s.get("tab") == "cases":
        # Event 1 opens the case player. Keep its export prompt, never a different event's.
        rows = (s.get("event_result") or {}).get("events", [])
        selected = (s.get("selected") or {}).get("event_id")
        if (not selected or not rows or selected != rows[0].get("event_id")
                or s.get("event_query") != s.get("quick_query") or s.get("frame_review")):
            return None
    elif s.get("tab") != ex.tab:
        return None
    if ex.tab == "motion":
        out = s.get("motion_result") or {}
        events = out.get("events", [])
        i = s.get("motion_rank", -1)
        if not 0 <= i < len(events) or not ex.matches(events[i]):
            return None
    elif ex.tab == "impact":
        panel = s.get("impact_panel")
        if ex.uid:
            if panel != "proof" or not ex.matches(s.get("impact_selection") or {}):
                return None
        elif panel == "proof":
            topic = (s.get("impact_result") or {}).get("topics") or []
            row = s.get("impact_selection") or {}
            if not topic or any(row.get(k) != topic[0][field] for k, field in (
                ("scene", "sample_scene"), ("uid", "sample_id"), ("focus", "sample_frame"),
                ("category", "category"),
            )):
                return None
        elif panel != "batch":
            return None
    elif s.get("event_query") != s.get("quick_query"):
        return None
    return ex


def exact_rank(ex, rows):
    hits = [i for i, row in enumerate(rows) if ex.matches(row)]
    if len(hits) != 1:
        raise ValueError("Missing or ambiguous example")
    return hits[0]


def launch(key):
    """Resolve against the live, full archive. Commit UI changes only after verification."""
    from .seg_eval.study import require_access
    from .seg_eval.audit import agent, impact, motion, motion_agent, report
    from .seg_eval.audit.motion_evidence import evidence

    ex = EXAMPLES[key]
    ds = ex.dataset
    require_access(ds)
    spec = report.prepare(ds, ARCHIVES[ds])
    s = agent.state(ds)
    updates = {}
    filters = {}
    if ex.tab == "motion":
        out = motion.analyze(spec, motion.Query(ex.category, behavior=ex.behavior))
        index = exact_rank(ex, out["events"])
        event = out["events"][index]
        clip = evidence(out, event)
        if key == "pedestrian":
            rows = [x for x in clip["rows"] if 9 <= x["n"] <= 26]
            if (event["first"], event["last"]) != (9, 26) or len(rows) != 18 or any(x["hits"] for x in rows):
                raise ValueError("Featured pedestrian no longer matches the archived episode")
    elif ex.tab == "impact":
        data = impact.current({"spec": spec})
        updates.update(impact_panel="batch", impact_result=data,
                       impact_generation=s.get("impact_generation", 0) + 1)
        if ex.uid:
            row = data["events"][exact_rank(ex, data["events"])]
            updates.update(impact_selection=row, impact_panel="proof")
    with report.report(spec) as r:
        if ex.tab == "events":
            from .seg_eval.audit import incidents

            filters = dict(classes=[r.names.index(ex.category)], codes=[], order="errors")
            updates["event_query"] = dict(filters)
            if not incidents.cached(updates, r)["events"]:
                raise ValueError("No matching incidents")
            updates["quick_query"] = dict(filters)
        agent.choose(ds, r, filters)
    if ex.tab == "motion":
        motion_agent.install(s, out, index)
        s["motion_clip"] = clip
    s.update(**updates, quick_key=key, quick_spec=spec, rev=s.get("rev", 0) + 1)
    return ex.tab


def suggested(ex, en):
    """Questions are drafts. Evidence is captured only when the user sends."""
    if ex.tab == "motion":
        follow = {
            "occlusion": ("请逐帧列出点数恢复后六帧的真值、命中和召回率。哪一帧才能确认恢复稳定？",
                          "Show GT, hits and recall for six scans from point recovery. When is stable recovery confirmed?"),
            "approach": ("看相邻三帧，类别混淆持续了吗？哪一帧漏点最多？",
                         "Compare the three adjacent scans. Does the confusion persist?"),
            "cross": ("前后各一帧的行人召回率如何？仅凭这一帧能确认横穿吗？",
                      "Compare recall with adjacent scans. Can one scan prove a crossing?"),
            "bicyclist": ("把当前帧这名骑行者的漏分点按上、中、下分区统计。错误集中在局部，还是遍布整个目标？",
                          "Compare upper, middle and lower misses. Is the error local or spread across the rider?"),
        }.get(ex.category if ex.behavior == "all" else ex.behavior, ("对照上一帧、当前帧和下一帧，列出命中、漏分和召回率，判断是短时跳变还是持续失效。",
                             "Compare hits, missed points and recall across three scans. Is the failure persistent?"))
        return (ex.question[en], follow[en], "Compare all speed bands for this class. Which has the most misses and which the highest miss rate?"
                if en else "保持当前案例，比较同类目标各速度档。哪档漏分比例最高，哪档漏点最多？")
    if ex.tab == "events":
        return (ex.question[en], "Open event 1" if en else "打开第 1 个事件的最差帧",
                "Export PDF" if en else "导出图文分析报告")
    return (ex.question[en], ("Open topic 1" if en else "打开第 1 个专题") if not ex.uid
            else ("How many errors are in the front corridor?" if en else "当前代表帧有多少错点落在自车前方带内？"),
            "Export impact report PDF" if en else "导出错分影响报告 PDF")
