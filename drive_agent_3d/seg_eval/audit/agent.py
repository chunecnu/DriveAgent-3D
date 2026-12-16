"""Model-agnostic audit actions. Both the local command path and the LLM use these functions."""

import re
import sqlite3
import streamlit as st
from agents import function_tool
from ..queries import category_name, model_name
from ..sources import DEFAULTS, TAXONOMY
from ..study import require_access
from ...public_site import public_site
from .catalog import DISPLAY, registry, GROUPS
from .report import prepare, report, summary
from .review import save, saved_frame, frame_addresses, open_frame, point_summary
from .events import ZH
from . import conditions as scenario
from .export import case_row

GUIDANCE = (
    """无监督聚类用 cluster，按漏分点降序的片段 rank 做成功对照和自动归因用 attribute。离群或未命中规则仅为候选，不能推断因果。全量跨版本回归用 regression，model 是旧版，candidate 是新版，whole=True 指全验证集。\n在分割评测页或要求单模型批量 Bad Case、16类失效、批量导出时使用 segmentation_audit。只读所选归档与 GT。
长尾发现用 discover，tail_page 翻页，tail_open 按 combination_id 或排名筛出全漏事件。长尾率为实例帧全漏率，只能说明关联。不要主动切换模型。split_by=instance 按实例隔离，只作探索。range_gap_pp、density_gap_pp、joint_gap_pp 为留出组同距离、同点数与两者匹配的补充对照，缺失不能当零。整帧漏分为 scope_fn，等于事件内 missed、合格但未入事件 non_event_fn、筛除或未关联 outside_cohort_fn 之和。
tags 为同时满足，any_tags 为至少一项，两个条件组之间取交集。“或”不能放进 tags。一般漏分事件用事件专用 codes=[17]，完全漏分用 [1]，连续全漏用 [11]，部分低召回用 [2]。发现长尾如需沿用当前条件省略两组参数，重置范围用 whole=True。查全验证集事件时没有指定条件就用 tags=[]、codes=[]，不要把待分析的特征、字典或示例当成筛选条件。指定环境时先用相同范围的 tag_catalog 核对，缺少标注时说明无法评估，不得报告为零失效或擅自放宽条件。
场景描述命中只说明整段文本含有关键词，不能确认每帧环境。sample_size 或 cohort_observations 为零时说明没有符合条件的观测，无法评估。事件跨度可含已恢复帧，不能当作连续全漏时长。
归并或查找实例事件用 events，按整份 summary 回答，event_page 翻页。event_evidence 取可核对的帧证据，event_open 跳转，event_save 保存。查询事件与原始案例分开，不可直接相加。整验证集用 whole=True。复测前可用 saved 查询保存 ID，指定 saved_ids 或明确要求全部时调用 retest。用 retest_page 查看结果、retest_open 打开修复与新增。不要将样本不足、单序列或估计 ID 推广到独立场景。
模型须为对应数据集归档。无需提供基线。按排名打开、翻页、保存、复测、框选统计及导出沿用当前报告。
在分割评测页，用户要求图文诊断报告时调用 export，默认 pdf，可选 html。图文报告内置可点击目录、结论和点云示例。
整帧正误对照用 compare_frame，可用 scene 和 start 指定原始帧。inspect 返回当前视图停帧的真值到预测转移，整帧时还含逐类指标。直接看分析要点可用 brief。解释时区分点级指标和实例条件，不推断模型内部原因。导出操作后引导用户在弹窗下载。
可用编号 BC-01 至 BC-16 依次为"""
    + "、".join(ZH)
    + """。仅用户明确要求保存或复测时执行。显示案例排名只截取前几条，导出保留全部匹配。
近距、方向、连续帧等实例条件逐帧判断。没有原生 ID 的 Waymo 实例为估计。不要把召回为零解释成检测系统失效。"""
)


def state(ds):
    return st.session_state.setdefault("audit_sessions", {}).setdefault(ds, {})


def private():
    return st.session_state.setdefault("audit_private", {}) if public_site() else None


def route(ds, tab):
    st.session_state["audit_request"] = (ds, tab)


def choose(ds, r, filters=None):
    s = state(ds)
    if s.get("spec") != r.spec:
        for key in ("cluster", "attribute", "regression", "diagnostic_mode"):
            s.pop(key, None)
        if "batch" in s:
            s["retest_scope_changed"] = True
        s.pop("batch", None)
        s.pop("retests", None)
    s.update(
        spec=r.spec,
        filters=filters or {},
        offset=0,
        selected=None,
        cursor=0,
        event_generation=s.get("event_generation", 0) + 1,
    )
    # A different scope invalidates the old playhead and any per-frame readout.
    s.pop("current", None)
    for key in (
        "frame_review",
        "roi",
        "changes",
        "seek",
        "saved_selection",
        "export",
        "similar",
        "event_result",
        "event_stamp",
        "event_rank",
        "event_query",
        "tail_result",
        "tail_stamp",
        "tail_parent",
        "show_tail",
        "tail_combination",
    ):
        s.pop(key, None)


def select(s, cursor, c):
    s.update(
        selected=c,
        cursor=cursor,
        offset=max(0, cursor // 8 * 8),
        resume=False,
        current=c["focus"],
    )
    for key in (
        "frame_review",
        "roi",
        "seek",
        "changes",
        "saved_selection",
        "similar",
        "last_rate",
    ):
        s.pop(key, None)


def resolve(ds, model, page):
    models = registry(ds)
    if model:
        return model if model in models else model_name(ds, model)
    for key in ("评测模型", "model", "着色", "分割模型"):
        if page and page.get(key) in models:
            return page[key]
    return state(ds).get("spec", {}).get("model") or DEFAULTS[ds][1]


def run(
    ds,
    action,
    *,
    model=None,
    category=None,
    codes=None,
    scene=None,
    start=None,
    end=None,
    rank=None,
    limit=5,
    minimum=None,
    min_points=None,
    min_distance=None,
    max_distance=None,
    front=False,
    half_width=None,
    unique=False,
    fmt=None,
    pad=None,
    group=None,
    threshold=None,
    metric=None,
    candidate=None,
    page=None,
    order="priority",
    case_id=None,
    whole=False,
    offset=0,
    event_id=None,
    target="focus",
    saved_ids=None,
    min_samples=None,
    min_tracks=None,
    min_units=None,
    uid=None,
    tags=None,
    any_tags=None,
    split_by=None,
    max_points=None,
    share=None,
    combination_id=None,
):
    if ds not in DISPLAY:
        raise ValueError("Unknown dataset")
    require_access(ds)
    s = state(ds)
    if split_by is not None and (
        split_by not in ("default", "instance") or action not in ("events", "discover")
    ):
        raise ValueError("Use split_by=default or instance for events/discover")
    if (tags or any_tags or max_points is not None) and action not in ("events", "discover"):
        raise ValueError("Tags require events or discover")
    from . import diagnostics

    if action in (
        "cluster_open",
        "attribute_open",
        "regression_open",
        "regression_frame_open",
        "cluster_page",
        "regression_page",
    ):
        mode, op = action.rsplit("_", 1)
        if op == "page":
            return diagnostics.digest(s, mode, offset, limit)
        return diagnostics.open_result(s, mode, rank if rank is not None else 1)
    if action in (
        "summary",
        "mine",
        "slices",
        "events",
        "discover",
        "tag_catalog",
        *diagnostics.ACTIONS,
    ):
        m = resolve(ds, model, page)
        if whole and any(v is not None for v in (scene, start, end)):
            raise ValueError("全验证集与场景或帧范围只能选一项 · Choose a single scope")
        # A follow-up discovery starts from the same observations as the page.
        # Never carry over outcome codes or event duration to the denominator.
        follow = (
            action == "discover"
            and not whole
            and scene is None
            and start is None
            and end is None
            and s.get("spec", {}).get("model") == m
        )
        prior = s.get("event_query", {}) if follow else {}
        if follow:
            if not tags and not any_tags:
                tags, any_tags = prior.get("tags"), prior.get("any_tags")
            if uid is None:
                uid = prior.get("uid")
            if max_points is None:
                max_points = prior.get("max_points")
        clips = None
        if (
            not whole
            and scene is None
            and start is None
            and end is None
            and (follow or action in diagnostics.ACTIONS or (page and page.get("评测模型")))
            and s.get("spec")
        ):
            prev = s["spec"]
            clips = prev.get("clips")
            scene, start, end = prev["scene"], prev["start"], prev["end"]
        if order not in ("priority", "span", "errors", "distance", "time"):
            raise ValueError("Unknown case order.")
        if group and group not in GROUPS[:-1]:
            raise ValueError("Unknown band")
        if group and action in ("mine", "events", "discover", *diagnostics.ACTIONS):
            raise ValueError(
                "Point bands are for scores. Use min_distance and max_distance for instances."
            )
        names = TAXONOMY[ds]
        classes = (
            [
                names.index(category_name(ds, c))
                for c in re.split(r"[、,，/]|或|和", category)
                if c.strip()
            ]
            if category
            else []
        )
        rules = {
            k: v
            for k, v in dict(
                minimum=None if minimum == 1 and action == "events" else minimum,
                min_points=min_points,
                min_distance=min_distance,
                max_distance=max_distance,
                half_width=half_width,
                front_only=front,
            ).items()
            if v is not None and v is not False
        }
        if ds == "semantickitti" and scene and scene not in ("08", "8"):
            raise ValueError("Validation sequence is 08.")
        if ds == "semantickitti" and (start is not None or scene):
            scene = "08"
        if scene and ds != "semantickitti":
            from .catalog import opened

            with opened(ds, m) as (db, _):
                scenes = [
                    r[0] for r in db.execute("SELECT distinct scene FROM frames ORDER BY scene")
                ]
            if scene.isdecimal():
                if ds == "nuscenes":
                    scene = f"scene-{int(scene):04d}"
                elif 1 <= int(scene) <= len(scenes):
                    scene = scenes[int(scene) - 1]
            if scene not in scenes:
                hits = [x for x in scenes if scene in x]
                if len(hits) != 1:
                    raise ValueError("Unknown or ambiguous validation scene")
                scene = hits[0]
        if min_distance == 0:
            rules.pop("min_distance", None)
        if (
            action in ("events", "discover", *diagnostics.ACTIONS)
            and not whole
            and (follow or action in diagnostics.ACTIONS or (page and page.get("评测模型")))
            and s.get("spec")
        ):
            carried = dict(s["spec"]["rules"])
            if min_distance is not None:
                carried.pop("min_distance", None)
            rules = {**carried, **rules}
        if follow and category is None:
            classes = prior.get("classes", [])
        if action == "tag_catalog" or (set(tags or ()) | set(any_tags or ())) & scenario.ENV.keys():
            from .catalog import opened
            from .report import spec_for

            with opened(ds, m) as (_, meta):
                scope_spec = spec_for(ds, m, meta, rules, scene, start, end, clips=clips)
            environment = scenario.Environment(scope_spec)
            if action == "tag_catalog":
                return environment.catalog()
            problem = environment.problem(tags or (), any_tags=any_tags or ())
            if problem:
                raise ValueError(
                    problem + " " + environment.problem(tags or (), True, any_tags or ())
                )
        spec = prepare(ds, m, rules, scene, start, end, clips=clips)
        with report(spec) as r:
            filters = dict(classes=classes, codes=codes or [], unique=unique, order=order)
            if set(rules) - {"minimum"}:
                filters["kind"] = "object"
            if action in diagnostics.ACTIONS:
                if len(classes) > 1 or codes or uid or minimum or group or unique:
                    raise ValueError("Use a single instance class with no case filters")
                data = diagnostics.compute(
                    spec,
                    action,
                    names[classes[0]] if classes else None,
                    resolve(ds, candidate, page) if candidate else None,
                    rank,
                    min_samples,
                    s.get("cluster"),
                )
                if spec != s.get("spec"):
                    choose(ds, r)
                diagnostics.remember(s, action, data)
                route(ds, "diagnostics")
                return diagnostics.digest(s, action, offset, limit)
            if action == "mine":
                from .report import conditions

                conditions(filters)
            if action in ("events", "discover"):
                from . import event_commands, event_view
                from .catalog import THINGS

                if any(names[c] not in THINGS[ds] for c in classes):
                    raise ValueError("非实例类别请用错误案例 / Use Cases for non-object classes")
                query = dict(
                    classes=classes,
                    codes=codes or [],
                    order=order,
                    min_frames=1 if minimum is None else minimum,
                    min_samples=prior.get("min_samples", 20)
                    if min_samples is None
                    else min_samples,
                    min_tracks=prior.get("min_tracks", 5) if min_tracks is None else min_tracks,
                    min_units=prior.get("min_units", 5) if min_units is None else min_units,
                    uid=uid or "",
                    tags=tags or [],
                    any_tags=any_tags or [],
                    split_by=split_by or prior.get("split_by", "default"),
                    max_points=max_points,
                )
                trial = dict(event_query=query)
                if action == "discover":
                    from . import long_tail

                    if codes or minimum:
                        raise ValueError(
                            "长尾发现需包括正常观测，请打开组合后再筛选事件类型 / Discover before filtering failures"
                        )
                    if share is None:
                        share = s.get("tail_share", 20) if follow else 20
                    result = long_tail.page(long_tail.start(trial, r, share), offset, limit)
                    result.update(
                        dataset=ds,
                        model=m,
                        revision=spec["revision"],
                        expected=r.info["expected"],
                        coverage=r.info["coverage"],
                        identity=r.info["evidence"],
                        rules=r.spec["rules"],
                        scene=r.spec["scene"],
                        first=r.spec["start"],
                        last=r.spec["end"],
                        clip_count=len(r.spec.get("clips", [])),
                    )
                else:
                    result = event_commands.event_page(trial, r, offset, limit)
                if codes == [17]:
                    filters["codes"] = []  # event-only selector, not a raw case code
                choose(ds, r, filters)
                event_view.sync(s, query, offset if action == "events" and result["results"] else 0)
                s.update(trial)
                route(ds, "events")
                if fmt:
                    s["export"] = fmt
                return result
            choose(ds, r, filters)
            if pad is not None:
                s["pad"] = max(0, min(pad, 50))
            data = summary(r.cube[GROUPS.index(group)], names) if group else r.summary
            out = dict(
                dataset=ds,
                model=m,
                coverage=r.info["coverage"],
                expected=r.info["expected"],
                scene=scene,
                start=start,
                end=end,
                evidence=r.info["evidence"],
                points=data["points"],
                miou=data["miou"],
                accuracy=data["accuracy"],
                group=group,
                metrics=[v for i, v in enumerate(data["rows"]) if not classes or i in classes],
                filters=filters,
                rules=spec["rules"],
            )
            from .findings import class_evidence

            if clips:
                out["scene_count"] = len(clips)
            out["weaknesses"] = class_evidence(r, classes, group)[:5]
            if action == "mine":
                count = r.count(filters)
                rows = list(r.cases(filters, max(1, min(limit, 20))))
                out.update(
                    matches=count,
                    distinct_instances=r.identities(filters),
                    results=[case_row(r, c) for c in rows],
                )
                if rows:
                    select(s, 0, rows[0])
                route(ds, "cases")
            elif action == "slices":
                out["groups"] = [
                    dict(band=b, **v)
                    for b, h in zip(GROUPS[:-1], r.cube)
                    for i, v in enumerate(summary(h, r.names)["rows"])
                    if i in (classes or [names.index(x["category"]) for x in out["weaknesses"]])
                ]
                if classes:
                    s["group_target"] = names[classes[0]]
                route(ds, "groups")
            else:
                route(ds, "summary")
            if fmt:
                s["export"] = fmt
            return out
    if not s.get("spec"):
        raise ValueError("先运行分割评测 / Run a segmentation audit first.")
    with report(s["spec"]) as r:
        c = s.get("selected")
        if action in ("tail_page", "tail_open"):
            from . import long_tail, event_commands

            if not s.get("tail_result"):
                raise ValueError("请先发现长尾组合 / Run discover first")
            if action == "tail_open":
                long_tail.choose(s, r, combination_id, rank)
                route(ds, "events")
                return event_commands.event_page(s, r, 0, limit)
            return long_tail.page(long_tail.current(s, r), offset, limit)
        if action in ("event_open", "event_save", "event_page", "event_evidence"):
            from .event_commands import handle

            return handle(s, r, action, event_id, rank, target, offset, limit, private())
        if action in ("open", "next", "previous"):
            if case_id is not None and action == "open":
                c = r.get(int(case_id))
                select(s, -1, c)
                route(ds, "cases")
                return dict(model=r.spec["model"], **case_row(r, c))
            i = (
                (rank if rank is not None else 1) - 1
                if action == "open"
                else s.get("cursor", 0) + (1 if action == "next" else -1)
            )
            c = next(r.cases(s["filters"], 1, i), None) if i >= 0 else None
            if not c:
                raise ValueError("没有这一项 / No such result.")
            select(s, i, c)
            if pad is not None:
                s["pad"] = max(0, min(pad, 50))
            route(ds, "cases")
            return dict(rank=i + 1, model=r.spec["model"], **case_row(r, c))
        if action == "roi":
            if not s.get("roi"):
                raise ValueError("请先在点云中框选 / Select a region first.")
            return s["roi"]
        if action in ("export", "brief"):
            from .diagnosis import point_facts, takeaways
            from .export import FORMATS

            facts = point_facts(r, s["filters"])
            result = dict(
                model=s["spec"]["model"],
                matching=r.count(s["filters"]),
                points=r.summary["points"],
                miou=r.summary["miou"],
                findings=takeaways(facts),
                findings_en=takeaways(facts, True),
                coverage=r.info["coverage"],
                expected=r.info["expected"],
            )
            if action == "export":
                fmt = (fmt or "pdf").lower()
                if fmt not in FORMATS:
                    raise ValueError("Unsupported report format")
                s["export"] = fmt
                result.update(format=fmt, dialog=True, raw_case_count=result["matching"])
                if s.get("show_tail") and s.get("tail_result"):
                    from . import long_tail

                    tail = long_tail.current(s, r)
                    result.update(
                        matching=tail["summary"]["candidates"],
                        matching_unit="long_tail",
                        query=tail["query"],
                    )
                elif s.get("event_result"):
                    from . import incidents

                    events = incidents.cached(s, r)
                    z = events["summary"]
                    result.update(
                        matching=z["events"],
                        matching_unit="events",
                        source_segments=z["cases"],
                        missed=z["missed"],
                        query=events["query"],
                        query_id=z["query_id"],
                    )
                else:
                    result["matching_unit"] = "cases"
                route(ds, s.get("tab", "cases"))
            return result
        if action in ("inspect", "compare_frame"):
            from .review import view_data
            from .catalog import opened, aligned
            import numpy as np

            model = (s.get("changes") or {}).get("model", r.spec["model"])
            full = s.get("frame_review")
            with opened(
                ds,
                model,
                s["changes"].get("revision") if s.get("changes") else r.spec["revision"],
            ) as (db, meta):
                if action == "compare_frame" or full is not None:
                    parked = full or {}
                    name = scene or parked.get("scene") or (c or {}).get("scene") or r.spec["scene"]
                    n = (
                        start
                        if action == "compare_frame" and start is not None
                        else parked.get("n", s.get("current"))
                    )
                    if action == "inspect":
                        name, n = parked.get("scene"), parked.get("n")
                    addresses = frame_addresses(r, db, model)
                    if not name and addresses and len({a for a, _ in addresses}) == 1:
                        name = addresses[0][0]
                    if (name, n) not in addresses:
                        raise ValueError(
                            "请选择评测范围内有预测的场景和帧 / Select an available scan in scope."
                        )
                    _, _, gt, pred, _, _ = aligned(db, meta, model, name, n)
                    result = point_summary(gt, pred, r.names)
                    if action == "compare_frame":
                        open_frame(s, name, n)
                        route(ds, "cases")
                    return dict(model=model, scene=name, frame=n, scope="frame", **result)
                if not c:
                    raise ValueError("Select a case first.")
                n = s.get("current", c["focus"])
                details = {}
                if s.get("changes"):
                    data = aligned(db, meta, model, c["scene"], n)
                    comparison = saved_frame(s["changes"], c, data, private())
                    if comparison is None:
                        raise ValueError("此帧仅供回放，未参与复测 / Context frame outside retest.")
                    area, (fixed, added, remaining) = comparison
                    bad = added | remaining
                    details = dict(
                        fixed=int(fixed.sum()),
                        new=int(added.sum()),
                        remaining=int(remaining.sum()),
                        reference=r.spec["model"],
                    )
                else:
                    data, area, bad = view_data(db, meta, model, c, n)
            gt, pred = data[2:4]

            def hist(a):
                return {
                    r.names[i]: int(v)
                    for i, v in enumerate(np.bincount(a, minlength=len(r.names)))
                    if v
                }

            info = case_row(r, c)
            if c["kind"] == "paired":
                info.update(category=None, evidence="all valid points")
            return dict(
                model=model,
                case=info,
                scene=c["scene"],
                frame=n,
                scope="case",
                **details,
                region=int(area.sum()),
                errors=int(bad.sum()),
                transitions=point_summary(gt, pred, r.names, bad)["transitions"],
                missed_as=hist(pred[bad]),
                truth=hist(gt[bad]),
                evidence=r.info["evidence"],
            )
        if action == "acceptance":
            if threshold is None:
                raise ValueError("Specify a threshold.")
            check = dict(
                metric=metric or "miou",
                threshold=threshold,
                category=category_name(ds, category),
                band=group,
                min_samples=min_samples,
                min_units=min_units,
            )
            result = list(r.assess([check]))
            if check not in s.setdefault("checks", []):
                s["checks"].append(check)
            route(ds, "acceptance")
            return result[0]
        if action in ("saved", "retest", "retest_open", "retest_page"):
            from .event_commands import saved_action

            return saved_action(
                s,
                r,
                action,
                resolve(ds, candidate, page) if candidate else None,
                saved_ids,
                category,
                resolve(ds, model, page) if model else None,
                offset,
                limit,
                private(),
            )
        if not c:
            raise ValueError("请先选择案例 / Select a case.")
        if action in ("save", "similar") and s.get("frame_review") is not None:
            raise ValueError("请先返回案例聚焦 / Switch back to the case before using this action.")
        if action in ("save", "similar") and (s.get("changes") or {}).get("reference_spec"):
            raise ValueError("Return to the source case first")
        if action == "save":
            info = save(
                s["spec"],
                c,
                private=private(),
                filters=s["filters"],
                cursor=s["cursor"],
            )
            return dict(saved=info["key"], scope="session" if public_site() else "workstation")
        if action == "similar":
            rows = r.similar(c, min(max(limit, 1), 20))
            s["similar"] = rows
            route(ds, "cases")
            return dict(results=[case_row(r, row) for row in rows])
    raise ValueError("Unknown operation")


def tools(page):
    @function_tool
    def segmentation_audit(
        action: str,
        dataset: str | None = None,
        model: str | None = None,
        category: str | None = None,
        codes: list[int] | None = None,
        scene: str | None = None,
        start: int | None = None,
        end: int | None = None,
        rank: int | None = None,
        limit: int = 5,
        minimum: int | None = None,
        min_points: int | None = None,
        min_distance: float | None = None,
        max_distance: float | None = None,
        front: bool = False,
        half_width: float | None = None,
        unique: bool = False,
        fmt: str | None = None,
        pad: int | None = None,
        group: str | None = None,
        threshold: float | None = None,
        metric: str | None = None,
        candidate: str | None = None,
        order: str = "priority",
        case_id: int | None = None,
        whole: bool = False,
        offset: int = 0,
        event_id: str | None = None,
        target: str = "focus",
        saved_ids: list[str] | None = None,
        min_samples: int | None = None,
        min_tracks: int | None = None,
        min_units: int | None = None,
        uid: str | None = None,
        tags: list[str] | None = None,
        any_tags: list[str] | None = None,
        split_by: str | None = None,
        max_points: int | None = None,
        share: int | None = None,
        combination_id: str | None = None,
    ) -> dict:
        """Single-model segmentation analysis. Actions brief (current findings), summary, mine, slices, inspect (current case or full frame), compare_frame (open full GT vs prediction, optional scene and native start), open, next, previous, similar, roi, save, retest, acceptance, export.
        cluster discovers candidate FN patterns for one object category (min_samples 3–100). attribute matches successful controls to the 1-based episode rank by FN. regression compares all classes of model A vs candidate B. cluster_page and regression_page use offset. cluster_open opens an episode, attribute_open a matched control, regression_open an event and regression_frame_open a frame by rank in these results.
        tag_catalog lists filters available for the requested scope. events and discover accept tags (AND), any_tags (OR), and max_points. Both groups must pass. Omit both to inherit current conditions for discover. whole=true resets the scope and cannot accompany scene, start or end. Events only: codes=[17] for any missed points in assigned objects, [1] all missed, [2] partial low recall, [11] sustained complete miss. An absent environment label means unknown, not zero failures. Use split_by=instance for disjoint track discovery (exploratory only), default for disjoint scenes or 100-scan blocks. front means x>0, front tag means a 90-degree sector. Ranges are [min_distance,max_distance). discover ranks uncommon combinations by excess all-missed observation rate, share (percent) caps discovery frequency. tail_page pages results, tail_open selects a combination_id or rank.
        events merges overlapping tracked failures (optional uid, category, codes 1,2,3,5-8,11-14, minimum frames). Full cohort summaries with support min_samples, min_tracks, min_units. Use event_page, event_evidence, event_open or event_save by event_id or 1-based rank (default current), target focus/onset/recovery/first/last.
        saved lists IDs. retest takes candidate, optional reference model, category, saved_ids. retest_page returns deduplicated totals and per-case rows. retest_open accepts one saved ID. offset is a zero-based page offset. Use next_offset until null.
        Dataset nuscenes, semantickitti, waymo or current. category can be comma-separated; codes are integers 1-16.
        Case order priority, span (longest first), errors, distance or time. Open by rank or report case_id.
        Use whole=true for full validation instead of current scope. Frame endpoints inclusive. Distances and half_width in meters restrict instances, minimum is a continuous frame count.
        Use group for a band e.g. 30-40, front, left, right, rear. Use export fmt pdf (default) or html for an illustrated report with linked contents. Raw formats: csv, xlsx, parquet or json.
        Acceptance takes metric miou, recall, iou, precision, fp, fn, longest_miss_s and threshold in percent/count/s.
        """
        from ..commands import current_dataset
        from ..agent import error_reply

        kwargs = locals().copy()
        allowed = run.__kwdefaults__
        try:
            ds = (dataset or current_dataset(page)).lower()
            return run(
                ds,
                action,
                page=page,
                **{k: v for k, v in kwargs.items() if k in allowed and k != "page"},
            )
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            sqlite3.Error,
            TypeError,
            IndexError,
        ) as exc:
            return error_reply(exc)

    return [segmentation_audit]


def local(prompt, page, en=False):
    from ..commands import current_dataset

    ds = current_dataset(page)
    q = prompt.strip().strip("！。？!?")
    if re.search(
        r"无监督聚类|未知失效模式发现|成功对照|成功样本对照|自动归因|跨版本回归|cluster failures",
        q,
        re.I,
    ):
        from . import diagnostics

        answer = diagnostics.local(q, page, en)
        if answer is not None:
            return answer
    explicit = re.match(r"^(?:批量评测|分割诊断|分割巡检|seg audit|bad\s*case\s*挖掘)", q, re.I)
    inside = page.get("页面") == "分割评测" or page.get("评测模型")
    event_intent = bool(
        re.search(
            r"长尾|全漏事件|归并.*事件|失效事件|事件证据|批量复测|long.tail|\bevents?\b", q, re.I
        )
    )
    if not (
        event_intent
        or explicit
        or inside
        or re.search(r"(?:自动挖掘|全面分析|批量分析).*(?:bad\s*case|失效案例|分割结果)", q, re.I)
    ):
        return None
    q = re.sub(
        r"(?:不要|无需|不需要|不用|不)(?:与|和)?\s*(?:对比|比较)?\s*baseline\s*(?:对比|比较)?",
        "",
        q,
        flags=re.I,
    )
    if inside or event_intent:
        from . import event_commands

        reply = event_commands.local(ds, q, page, en)
        if reply is not None:
            return reply
    if inside and not explicit:
        full = re.fullmatch(
            r"(?:请|帮我|给我)?(?:打开|切到|看|显示|查看)?(?:第\s*(\d+)\s*帧的?)?(?:整帧对比|整帧正误|整帧对照|full frame|compare frame)",
            q,
            re.I,
        )
        inspect = re.fullmatch(
            r"这些点被分成了什么|这帧错分成什么|当前帧误分去向|inspect|(?:这一帧的|这帧的|这些)?错误点原来是什么[，, ]*预测成了什么|What were this scan.s misclassified points originally labeled",
            q,
            re.I,
        )
        if full or inspect:
            res = run(
                ds,
                "compare_frame" if full else "inspect",
                start=int(full[1]) if full and full[1] else None,
            )
            parts = [f"{res['scene']} · {res['frame']:06d}"]
            if res["scope"] == "frame":
                parts.append(("Correct " if en else "正确 ") + f"{res['correct']:,}")
                parts.append(("Ignored " if en else "忽略 ") + f"{res['ignored']:,}")
            parts.append(("Errors " if en else "错误点 ") + f"{res['errors']:,}")
            if "fixed" in res:
                for text, name in zip(
                    ("Fixed", "New", "Remaining") if en else ("已修复", "新增", "仍错误"),
                    ("fixed", "new", "remaining"),
                ):
                    parts.append(f"{text} {res[name]:,}")
            lines = [" · ".join(parts)]
            if res["transitions"]:
                lines.append("GT → Prediction" if en else "原始标注 → 模型预测")
                if len(res["transitions"]) > 5:
                    lines[-1] += " (Top 5)" if en else "（按错误点数列前 5 项）"
                lines.append(
                    "\n".join(
                        f"- {v['truth']} → {v['prediction']}　{v['points']:,}"
                        for v in res["transitions"][:5]
                    )
                )
            return "\n\n".join(lines)
    if re.search("对比|比较|compare|相较", q, re.I):
        return None
    for k in DISPLAY:
        if k in q.lower() or (k == "semantickitti" and "semkitti" in q.lower()):
            ds = k
    fmt = next(
        (e for e in ("csv", "parquet", "json", "xlsx", "pdf", "html") if e in q.lower()),
        None,
    )
    if re.search("excel", q, re.I):
        fmt = "xlsx"
    if re.search("导出|下载|export|download|生成.*报告|出.*图文|illustrated report", q, re.I):
        fmt = fmt or "pdf"
    rank = re.search(r"第\s*(\d+|[一二三四五六七八九十])\s*(?:个|名|例)", q)

    def number(v):
        return int(v) if v.isdigit() else "一二三四五六七八九十".index(v) + 1

    tr = lambda a, b: b if en else a
    if inside and not explicit:
        brief = re.fullmatch(
            r"(?:请|帮我|给我)?(?:总结|提炼|分析|看)?(?:当前|本次)?(?:分析要点|核心结论|报告摘要|评测结论|诊断摘要|brief|key findings)",
            q,
            re.I,
        )
        # Only consume direct report requests here. Questions with extra conditions
        # must reach the analysis tool rather than silently reusing the old filters.
        extra = re.sub(
            r"请|帮我|给我|现在|把|将|的|这份|一份|一个|当前|本次|这次|刚才|结果|评测|诊断|总结|分析|报告|图文|图片|有图有表|分割|带有|带|目录|图表|可点击|导出|下载|生成|制作|出|给|我|为|成|[，, ]"
            r"|PDF|HTML|Excel|CSV|Parquet|JSON|xlsx|export|download|generate|an?|the|illustrated|report|with|contents|charts|current|review|summary",
            "",
            q,
            flags=re.I,
        )
        if brief or (fmt and not extra):
            result = run(ds, "brief" if brief else "export", fmt=fmt)
            lines = result["findings_en" if en else "findings"]
            intro = f"**{DISPLAY[ds]} · {result['model']}**"
            if result["coverage"]["ok"] < result["expected"]:
                intro += tr(" · 覆盖不完整", " · Partial coverage")
            if not brief:
                intro += " · " + fmt.upper()
                if result["matching_unit"] == "events":
                    lines.insert(
                        0,
                        tr(
                            f"当前事件 {result['matching']:,} 个 · 归并前片段 {result['source_segments']:,} 个 · 独立案例表 {result['raw_case_count']:,} 行。",
                            f"{result['matching']:,} events from {result['source_segments']:,} segments · separate cases table {result['raw_case_count']:,} rows.",
                        ),
                    )
                elif result["matching_unit"] == "long_tail":
                    lines.insert(
                        0,
                        tr(
                            f"长尾候选 {result['matching']:,} 个。",
                            f"{result['matching']:,} tail candidates.",
                        ),
                    )
                if fmt in ("html", "pdf"):
                    lines.append(
                        tr(
                            "在弹窗中下载图文报告。从首页目录可跳转到具体案例。",
                            "Download the visual report from the dialog. Use the contents to jump to cases.",
                        )
                        if result["matching"]
                        else tr(
                            "没有匹配的案例，报告保留评测分析和目录。",
                            "No matches. The report retains findings and contents.",
                        )
                    )
                else:
                    lines.append(
                        tr(
                            "请在导出窗口选择明细表并生成文件。",
                            "Choose the tables and generate the file in the export dialog.",
                        )
                    )
            return intro + "\n\n" + "\n\n".join(lines)
        case_id = re.fullmatch(r"(?:打开案例\s*(?:编号|ID|#)|open case id\s*)\s*(\d+)", q, re.I)
        eng_rank = re.fullmatch(r"open case (\d+)", q, re.I)
        if case_id or eng_rank:
            out = run(
                ds,
                "open",
                case_id=int(case_id[1]) if case_id else None,
                rank=int(eng_rank[1]) if eng_rank else 1,
            )
            return f"{out['scene']} · {out['focus']} · {out['category']} · {out['codes']}"
        if (
            re.fullmatch(
                r"(?:请|帮我|给我)?(?:打开|回放|查看|看|定位)?第\s*(?:\d+|[一二三四五六七八九十])\s*(?:个|名|例)(?:案例)?(?:[，, ]*(?:回放|看)?前后\d+帧)?",
                q,
            )
            and rank
        ):
            pad = re.search("前后([0-9]+)帧", q)
            out = run(ds, "open", rank=number(rank[1]), pad=int(pad[1]) if pad else None)
            return (
                tr("已定位", "Focused")
                + f" **{out['scene']} · {out['focus']}** · {out['category']} · {out['codes']}"
            )
        for regex, action in [
            ("下一个(?:案例)?|下一例|next", "next"),
            ("上一个(?:案例)?|上一例|previous", "previous"),
            ("保存(?:当前|这个)?案例|save", "save"),
            ("(?:查找|查看)?相似案例|similar", "similar"),
            ("(?:分析|统计)?框选(?:区域)?(?:结果)?|roi", "roi"),
        ]:
            if re.fullmatch(regex, q, re.I):
                result = run(ds, action, fmt=fmt)
                if action == "save":
                    return tr("已保存案例 ", "Saved ") + result["saved"]
                if action == "similar":
                    return tr(
                        "相似案例已列在回放下方。",
                        "Similar cases are listed below the replay.",
                    )
                if action == "roi":
                    return (
                        f"{result['points']:,} "
                        + tr("有效点", "valid points")
                        + f" · mIoU {result['miou']} %"
                    )
                return f"{result['scene']} · {result['focus']} · {result['category']}"
    if not explicit and not re.search(
        r"bad\s*case|自动挖掘|分割结果巡检|连续全漏|连续漏分", q, re.I
    ):
        return None
    if re.search(
        r"高度|scene-|最后|怎么|为什么|建议|如何|原因|是否|哪些方面|百分|精度|召回率|mIoU|按方向|左侧|右侧|后方|第\s*\d+\s*帧|第\s*\d+\s*场景",
        q,
        re.I,
    ):
        return None
    if not explicit and not inside:
        return None
    codes = [int(x) for x in re.findall(r"BC[- ]?(\d+)", q, re.I)]
    if not codes:
        codes = [
            i + 1 for i, v in enumerate(ZH) if v in q and not (v == "误报" and "持续误报" in q)
        ]
    if not codes and re.search(r"连续.*(?:全漏|漏分|完全漏检)", q):
        codes = [11]
    model_match = re.search(
        r"(?:LitePT-S|SPVCNN|PTv3)?[ ·]*(?:RangeProto|Baseline)(?:[ ·]+epoch\s*\d+)?",
        q,
        re.I,
    )
    known = next((m for m in registry(ds) if m in q), None)
    if not known and not model_match and re.search(r"epoch|PTv3|LitePT|SPVCNN|权重|归档", q, re.I):
        return None
    words = [
        "行人",
        "自行车",
        "汽车",
        "植被",
        "停车场",
        "建筑物",
        "人行道",
        "卡车",
        "摩托车",
        "交通标志",
        "树干",
        "围栏",
        "地形",
    ]
    aliases = [k for k in words if k in q] + [
        name
        for name in TAXONOMY[ds]
        if re.search(r"(?<![a-z_-])" + re.escape(name) + r"(?![a-z_-])", q, re.I)
    ]
    if "摩托车骑手" in q:
        aliases = ["motorcyclist" if k == "摩托车" else k for k in aliases]
    cats = list(dict.fromkeys(category_name(ds, c) for c in aliases))
    top = re.search(r"(\d+)\s*(?:个案例|例)", q)
    length = re.search(r"连续(?:至少|不少于|≥|>=)?\s*(\d+)\s*帧", q)
    points = re.search(
        r"(?:每帧|真值点数)\s*(?:(?:真值点数)?(?:至少|不少于|≥|>=))?\s*(\d+)\s*(?:个)?(?:真值)?点",
        q,
    )
    band = re.search(r"(?:(\d+(?:\.\d+)?)\s*[-—–~至到]\s*)?(\d+(?:\.\d+)?)\s*(?:米|m\b)", q, re.I)
    sequence = re.search(r"序列\s*(\d+)", q)
    if sequence and (ds != "semantickitti" or int(sequence[1]) != 8):
        return None
    if (
        ("米" in q and not band)
        or (re.search(r"\d+\s*帧", q) and not length)
        or re.search("以外|大于|宽度|点数超过", q)
    ):
        return None
    order = (
        "span"
        if re.search("最长|时长|持续时间", q)
        else "errors"
        if re.search("错误点最多|漏分点最多", q)
        else "priority"
    )
    out = run(
        ds,
        "mine",
        category=",".join(cats),
        model=known or (model_match[0].strip() if model_match else None),
        codes=codes,
        fmt=fmt,
        page=page,
        limit=int(top[1]) if top else 5,
        order=order,
        min_distance=float(band[1]) if band and band[1] else None,
        max_distance=float(band[2]) if band else None,
        minimum=int(length[1]) if length else None,
        min_points=int(points[1]) if points else None,
        front="前方" in q,
        unique="去重" in q,
        whole=bool(re.search("整个|全部|全验证集", q)),
    )
    first = out["results"][:5]
    text = (
        f"**{DISPLAY[ds]} · {out['model']}**  \n"
        + tr("评测范围有效帧", "Valid frames")
        + f" {out['coverage']['ok']:,}/{out['expected']:,} · mIoU {out['miou']:.2f}%\n\n"
        + tr("匹配案例", "Matching cases")
        + f" **{out['matches']:,}**"
    )
    text += " · " + tr("涉及实例", "Instances") + f" {out['distinct_instances']:,}"
    if out["weaknesses"]:
        weak = out["weaknesses"][0]
        text += (
            "\n\n"
            + tr("所查类别最低 IoU", "Lowest selected class IoU")
            + f" **{weak['category']} {weak['iou']:.2f}%** · FN {weak['fn']:,} · FP {weak['fp']:,}"
        )
        if weak["missed_as"]:
            text += (
                tr(" · 主要漏分去向", " · Top FN destination")
                + f" {weak['missed_as']} ({weak['fn_share_pct']:.1f}%)"
            )
    if cats and (points or length or band):
        text += tr(
            "。点级指标使用完整评测范围，实例筛选只约束案例。",
            " Point scores cover all evaluated points. Instance limits apply to cases.",
        )
    if ds == "waymo":
        text += tr(" · 实例为聚类关联估计", " · estimated associations")
    for j, c in enumerate(first, 1):
        text += (
            f"\n\n{j}. {c['scene']} · {c['category']} · {c['first']}–{c['last']} · {c['codes']} · {c['errors']:,} "
            + tr("个错误点", "errors")
        )
    return text
