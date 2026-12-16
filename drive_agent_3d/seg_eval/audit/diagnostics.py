"""One scoped state and action contract shared between chat and the workbench."""

import re
from . import catalog, controls, discovery, regression
from ..sources import EVIDENCE

ACTIONS = ("cluster", "attribute", "regression")
FIELDS = (
    "rank",
    "pattern",
    "scene",
    "uid",
    "first",
    "last",
    "focus",
    "support",
    "errors",
    "recall",
    "rule_overlap",
    "event_id",
    "major",
    "distance",
)


def compute(
    spec,
    action,
    category=None,
    candidate=None,
    rank=None,
    minimum=None,
    prior=None,
    progress=None,
    verify_raw=False,
):
    ds = spec["dataset"]
    catalog.require_access(ds)
    if action not in ACTIONS:
        raise ValueError("Invalid diagnostic mode")
    if action == "regression":
        if not candidate or category or rank is not None or minimum is not None:
            raise ValueError(
                "回归比较全部类别，请提供候选模型 / Supply candidate and omit category"
            )
        return dict(regression=regression.compare(spec, candidate, progress, verify_raw=verify_raw))
    if candidate or (rank is not None and action == "cluster"):
        raise ValueError("Use rank with attribute and candidate with regression")
    if prior and prior["spec"] != spec:
        prior = None
    category = (
        category
        or (prior or {}).get("category")
        or ("person" if ds == "semantickitti" else "pedestrian")
    )
    if minimum is None:
        minimum = (prior or {}).get("min_samples", 5)
    if (
        not prior
        or prior["category"] != category
        or prior["min_samples"] != minimum
        or action == "cluster"
    ):
        prior = discovery.discover(spec, category, minimum)
    result = dict(cluster=prior, attribute=None)
    if action == "attribute":
        result["attribute"] = controls.match(prior, rank if rank is not None else 1)
    return result


def remember(s, action, data):
    s.update(data)
    s["diagnostic_mode"] = action
    s["diagnostic_generation"] = s.get("diagnostic_generation", 0) + 1


def digest(s, topic, offset=0, limit=5):
    if type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
        raise ValueError("Invalid page")
    end = offset + min(limit, 20)
    mode = "regression" if topic == "regression" else "cluster"
    z = s.get(mode)
    if not z or z["spec"] != s["spec"]:
        raise ValueError("Run the analysis first")
    ds = s["spec"]["dataset"]
    catalog.require_access(ds)
    names = catalog.TAXONOMY[ds]
    total = max(len(z["events"]), len(z.get("frames", [])), len(z.get("missing", [])))
    common = dict(
        spec=s["spec"],
        instance_source=EVIDENCE[ds],
        total_events=len(z["events"]),
        next_offset=end if total > end else None,
    )
    if mode == "regression":
        return dict(
            common,
            **{
                k: v
                for k, v in z.items()
                if k not in ("frames", "missing", "rows", "events", "transitions")
            },
            events=[dict(e, category=names[e["cls"]]) for e in z["events"][offset:end]],
            worst_frames=z["frames"][offset:end],
            classes=z["rows"],
            top_transitions=z["transitions"][:5],
            missing=z["missing"][offset:end],
            event_definition="Recall strictly below threshold. Resolved may still have missed points.",
        )
    out = dict(
        common,
        category=z["category"],
        observations=z["observations"],
        pattern_count=len(z["patterns"]),
        outside_rules=z["outside_rules"],
        noise=z["noise"],
        unassigned=z["unassigned"],
        patterns=z["patterns"][offset:end],
        method=z.get("method"),
        events=[
            {k: e[k] for k in FIELDS}
            | dict(destination=names[e["major"]] if e["major"] is not None else None)
            for e in z["events"][offset:end]
        ],
        interpretation="Exploratory only. -1 noise, 0 insufficient. Ranks by FN count.",
    )
    if topic == "attribute":
        out.update(
            attribution=s["attribute"],
            matching="Different track, same class, recall >=95% and higher, azimuth ±30°, size ratio <=1.5, horizontal distance ±max(3m,15%)",
        )
    return out


def open_result(s, mode, rank):
    from . import agent

    if not s.get(mode.removesuffix("_frame")):
        raise ValueError("Run this analysis before opening a result")
    spec = s["spec"]
    ds = spec["dataset"]
    catalog.require_access(ds)
    if mode in ("cluster", "attribute"):
        result = s["cluster"]
        items = result["events"] if mode == "cluster" else s["attribute"]["controls"]
    else:
        result = s["regression"]
        items = result["events" if mode == "regression" else "frames"]
    if result["spec"] != spec or type(rank) is not int or not 1 <= rank <= len(items):
        raise ValueError("Invalid result or rank")
    item = items[rank - 1]
    if mode in ("cluster", "attribute"):
        case = item
    else:
        obj = mode == "regression"
        focus = item["focus"] if obj else item["n"]
        case = dict(
            id=0,
            kind="object" if obj else "paired",
            tags="",
            priority=None,
            score=None,
            scene=item["scene"],
            cls=item.get("cls", 0),
            uid=item.get("uid", ""),
            focus=focus,
            first=item.get("first", focus),
            last=item.get("last", focus),
            span_s=None,
            major=None,
            errors=item["new_fn"] if obj else item["new"] + item["both_wrong"],
            support=item["gt"] if obj else item["points"],
            cells=None,
            context_first=item.get("first", focus),
            context_last=item.get("last", focus),
        )
    agent.select(s, -1, dict(case, diagnostic=mode))
    if mode in ("regression", "regression_frame"):
        s["changes"] = dict(
            reference_spec=spec, model=result["candidate"], revision=result["candidate_revision"]
        )
    s.update(seek=case["focus"], generation=s.get("generation", 0) + 1)
    agent.route(ds, "cases")
    return dict(scene=case["scene"], frame=case["focus"], mode=mode, rank=rank)


def local(q, page, en):
    """Only intercept unambiguous commands. Other phrasings use the tool schema."""
    from ..commands import current_dataset
    from . import agent

    ds = current_dataset(page)
    text = re.sub(r"^(?:请|帮我|给我|请帮我|请给我)?\s*", "", q)
    lead = r"(?:(?:对|分析)\s*)?(?:(全量|整个验证集)\s*)?"
    cluster = re.fullmatch(
        lead
        + r"(行人|汽车|自行车|卡车|摩托车|[\w-]+?)?\s*(?:的|做|进行|失效事件|bad\s*case|\s)*(?:无监督聚类|未知失效模式发现|cluster failures)",
        text,
        re.I,
    )
    match = re.fullmatch(
        r"(?:给|为|对)?(行人|汽车|自行车|卡车|摩托车)?第\s*(\d+)\s*个?(?:失效)?(?:事件|片段|案例)(?:找|做|进行|匹配)?(?:成功样本对照|成功对照|自动归因)(?:和自动归因)?",
        text,
    )
    pair = re.fullmatch(
        lead
        + r"(?:对比|比较)?\s*((?:(?:PTv3|LitePT-S|SPVCNN)\s+)?(?:Baseline|RangeProto))\s*(?:和|与|到|→|->)\s*((?:(?:PTv3|LitePT-S|SPVCNN)\s+)?(?:Baseline|RangeProto))\s*(?:做|进行)?(全量)?跨版本回归(?:分析)?",
        text,
        re.I,
    )
    if not (cluster or match or pair):
        return None
    if pair:
        z = agent.run(
            ds,
            "regression",
            model=pair[2],
            candidate=pair[3],
            whole=bool(pair[1] or pair[4]),
            page=page,
        )
        delta = z["delta_miou"]
        from ...model_labels import model_label

        pair_name = model_label(z["spec"]["model"]) + " → " + model_label(z["candidate"])
        return (
            pair_name
            + " · "
            + f"{z['matched']:,} / {z['expected']:,} "
            + ("scans" if en else "帧")
            + ("" if z["complete"] else (" (matched only)" if en else "（缺帧，仅统计配对交集）"))
            + (f" · ΔmIoU {delta:+.2f} pp" if delta is not None else "")
            + (
                f" · Fixed {z['corrected']:,} · New {z['new']:,} · Still wrong {z['both_wrong']:,}"
                if en
                else f" · 修复 {z['corrected']:,} 点 · 新增 {z['new']:,} 点 · 仍错 {z['both_wrong']:,} 点"
            )
        )
    if match:
        a = agent.run(ds, "attribute", rank=int(match[2]), category=match[1], page=page)[
            "attribution"
        ]
        lead = f"{a['anchor']['scene']} / {a['anchor']['focus']:06d} · {len(a['controls'])} "
        lines = [
            controls.CHECKS[h["feature"]][int(en)] + f" ({h['value']:.2f} vs {h['median']:.2f})"
            for h in a["hypotheses"]
        ]
        return (
            lead
            + ("matched tracks. Exploratory only." if en else "个成功对照。差异仅用于排查。")
            + "\n\n"
            + (
                "\n\n".join(lines)
                or ("Insufficient evidence." if en else "现有证据不足以解释差异。")
            )
        )
    category = cluster[2]
    if category:
        try:
            from ..queries import category_name

            category = category_name(ds, category)
        except ValueError:
            return None
    z = agent.run(ds, "cluster", category=category, whole=bool(cluster[1]), page=page)
    return f"{ds} · {z['category']} · " + (
        f"{z['total_events']:,} episodes, {z['pattern_count']} clusters, {z['noise']} noise points. Exploratory only."
        if en
        else f"{z['total_events']:,} 个漏分片段，{z['pattern_count']} 个候选簇，{z['noise']} 个离群，{z['unassigned']} 个样本不足未聚类。{z['outside_rules']} 个片段未与现有实例规则重叠，仍需回放确认。"
    )
