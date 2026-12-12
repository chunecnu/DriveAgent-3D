"""Structured evidence receipts for local commands and the general Agent."""

import re
from . import batch, incidents, event_view
from .review import save, saved
from ..queries import category_name


def event_page(s, r, offset, limit):
    data = incidents.cached(s, r)
    items = data["events"]
    if offset < 0 or limit < 1:
        raise ValueError("Invalid page")
    size = min(limit, 20)
    group = items[offset : offset + size]
    return dict(
        dataset=r.spec["dataset"],
        model=r.spec["model"],
        revision=r.spec["revision"],
        rules=r.spec["rules"],
        scene=r.spec["scene"],
        first=r.spec["start"],
        last=r.spec["end"],
        clip_count=len(r.spec.get("clips", [])),
        query=data["query"],
        coverage=r.info["coverage"],
        expected=r.info["expected"],
        identity=r.info["evidence"],
        summary=data["summary"],
        provenance=data["provenance"],
        offset=offset,
        next_offset=offset + size if offset + size < len(items) else None,
        scope="All matching object events. Cohort recall uses all eligible GT observations including successes. Event counts do not include frame-only errors.",
        results=[incidents.row(r, e) for e in group],
    )


def handle(s, r, action, event_id, rank, target, offset, limit, private):
    from .agent import route

    ds = r.spec["dataset"]
    if action == "event_page":
        return event_page(s, r, offset, limit)
    data = incidents.cached(s, r)
    items = data["events"]
    i = (
        next((j for j, e in enumerate(items) if e["event_id"] == event_id), -1)
        if event_id
        else (rank - 1 if rank is not None else s.get("event_rank", 0))
    )
    if not 0 <= i < len(items):
        raise ValueError("当前范围内没有该事件，请先查询 / Event not in the current scope")
    event = items[i]
    receipt = dict(
        event=incidents.row(r, event),
        rank=i + 1,
        revision=r.spec["revision"],
        model=r.spec["model"],
        query_id=data["summary"]["query_id"],
    )
    if action == "event_open":
        if target not in ("focus", "onset", "recovery", "first", "last"):
            raise ValueError("Unknown event frame")
        event_view.open_event(s, event, target)
        receipt.update(frame=event[target])
    elif action == "event_save":
        info = save(r.spec, event, private=private, filters=s["filters"])
        receipt.update(saved=info["key"], scope="session" if private is not None else "workstation")
    else:
        series = incidents.timeline(r, event)
        if offset < 0 or limit < 1:
            raise ValueError("Invalid evidence page")
        stop = offset + min(limit, 30)
        receipt.update(
            cohort=data["summary"],
            query=data["query"],
            rules=r.spec["rules"],
            evidence=[
                x
                for x in series
                if x["frame"] in {event[k] for k in ("first", "onset", "focus", "last", "recovery")}
            ],
            timeline=series[offset:stop],
            frames=len(series),
            next_offset=stop if stop < len(series) else None,
        )
        route(ds, "events")
    s.update(event_rank=i, event_generation=s.get("event_generation", 0) + 1)
    return receipt


def saved_action(s, r, action, candidate, ids, category, model, offset, limit, private):
    from .agent import route

    ds = r.spec["dataset"]
    if action == "retest_page":
        if "batch" not in s:
            raise ValueError("先完成批量复测 / Retest saved cases first")
        return batch.page(s["batch"], offset, limit)
    entries = {entry["key"]: entry for entry in saved(ds, private)}
    if ids is not None and (not ids or set(ids) - entries.keys()):
        raise ValueError("请使用当前案例库中的完整 ID / Use exact saved IDs")
    cats = (
        {category_name(ds, x) for x in re.split("[、,，/]|或|和", category)} if category else set()
    )
    chosen = [
        k
        for k, e in entries.items()
        if (ids is None or k in ids)
        and (not cats or r.names[e["case"]["cls"]] in cats)
        and (not model or e["spec"]["model"] == model)
    ]
    if offset < 0 or limit < 1:
        raise ValueError("Invalid page")
    if action == "saved":
        stop = offset + min(limit, 20)
        return dict(
            total=len(chosen),
            next_offset=stop if stop < len(chosen) else None,
            results=[
                dict(
                    saved_id=k,
                    scene=entries[k]["case"]["scene"],
                    first=entries[k]["case"]["first"],
                    last=entries[k]["case"]["last"],
                    event_id=entries[k]["case"].get("event_id"),
                    category=r.names[entries[k]["case"]["cls"]],
                    reference=entries[k]["spec"]["model"],
                )
                for k in chosen[offset:stop]
            ],
        )
    if action == "retest_open":
        if len(chosen) != 1:
            raise ValueError("请选择一个复测案例 / Select one saved ID")
        e = batch.reopen(s, entries[chosen[0]], True)
        return dict(
            scene=e["scene"],
            frame=e["focus"],
            saved_id=chosen[0],
            candidate=s["changes"]["model"],
        )
    if not candidate:
        raise ValueError("请指定复测模型 / Specify a candidate")
    result = batch.run(s, ds, candidate, chosen, private)
    route(ds, "acceptance")
    return batch.page(result, offset, limit)


def local(ds, q, page, en):
    from .agent import run

    t = lambda zh, eng: eng if en else zh
    if re.fullmatch(
        r"(?:用|使用)?\s*(?:Baseline|RangeProto)\s*(?:批量)?复测(?:全部|所有)?已保存(?:的)?(?:案例|事件)",
        q,
        re.I,
    ):
        candidate = re.search("Baseline|RangeProto", q, re.I)[0]
        z = run(ds, "retest", candidate=candidate)
        lines = [
            t(
                f"已完整复测 {z['complete']} / {z['cases']} 个案例，共涉及 {z['scans']} 帧。",
                f"{z['complete']} / {z['cases']} cases complete across {z['scans']} scans.",
            )
        ]
        for v in z["groups"]:
            lines.append(
                f"{v['reference']} → {v['candidate']} · {v['category']} · {v['direction']}　"
                + t(
                    f"修复 {v['fixed']:,}，新增 {v['new']:,}，仍错 {v['remaining']:,} 点。",
                    f"{v['fixed']:,} fixed, {v['new']:,} new, {v['remaining']:,} remaining.",
                )
            )
        return "\n\n".join(
            lines
            + [
                t(
                    "分组按对齐点去重，完整结果见「验收与复测」。",
                    "All deduplicated groups are in Acceptance & retest.",
                )
            ]
        )
    if re.fullmatch(r"(?:打开|查看|高亮)第\s*\d+\s*个复测(?:结果|案例)", q):
        j = int(re.search(r"\d+", q)[0])
        result = run(ds, "retest_page", offset=j - 1, limit=1)
        if not result["rows"]:
            raise ValueError("未找到对应复测结果")
        v = result["rows"][0]
        run(ds, "retest_open", saved_ids=[v["case_id"]])
        return f"{v['scene']} · {v['first']}–{v['last']} · {v['candidate']}　" + t(
            f"修复 {v['fixed']}，新增 {v['new']}，仍错 {v['remaining']} 点。",
            f"{v['fixed']} fixed, {v['new']} new, {v['remaining']} remaining.",
        )
    if re.fullmatch(
        r"(?:请|帮我|给我)?(?:打开|看|查看|保存|定位|跳到|回放|显示)?(?:当前|这个|第\s*\d+\s*个?)?(?:失效)?事件(?:的)?(?:证据|统计依据|最差帧|首次失效帧?|恢复帧|首帧|末帧)?|查看统计依据|(?:open|save) (?:current )?event(?: \d+)?",
        q,
        re.I,
    ):
        rank = re.search(r"\d+", q)
        target = next(
            (
                v
                for k, v in (
                    ("恢复", "recovery"),
                    ("首次失效", "onset"),
                    ("首帧", "first"),
                    ("末帧", "last"),
                )
                if k in q
            ),
            "focus",
        )
        op = (
            "event_save"
            if re.search("保存|save", q, re.I)
            else "event_evidence"
            if re.search("证据|依据", q)
            else "event_open"
        )
        v = run(ds, op, rank=int(rank[0]) if rank else None, target=target)
        e = v["event"]
        header = f"**{e['category']} · {e['instance']}**　{e['scene']} · {e['first']}–{e['last']}　`{e['event_id']}`"
        if "saved" in v:
            return (
                header
                + "\n\n"
                + t("已保存原始点序与错误掩码。", "Saved point order and error masks.")
                + f" `{v['saved']}`"
            )
        if "frame" in v:
            return header + "\n\n" + t(f"已定位第 {v['frame']} 帧。", f"Opened scan {v['frame']}.")
        return (
            header
            + "\n\n"
            + t(
                f"归并了 {e['raw_cases']} 条诊断，去重后有 {e['support']:,} 个真值点，漏分 {e['errors']:,} 点。",
                f"{e['raw_cases']} sources · {e['errors']:,} misses among {e['support']:,} GT points.",
            )
            + "\n\n"
            + t("关键帧正确点 / 真值点　", "Hits / GT by scan · ")
            + " · ".join(f"{x['frame']}　{x['hits']} / {x['points']}" for x in v["evidence"])
        )
    # Only intercept commands whose every condition can be parsed locally.
    if re.fullmatch(r"(?:筛选|查看|打开)第\s*\d+\s*个(?:长尾)?组合|open combination \d+", q, re.I):
        rank = int(re.search(r"\d+", q)[0])
        d = run(ds, "tail_open", rank=rank)
        z = d["summary"]
        return t(
            f"第 {rank} 个组合命中 {z['sample_size']:,} 个实例帧，其中 {z['event_frames']:,} 次全漏，归为 {z['events']:,} 个事件。可继续说「打开第 1 个事件的最差帧」。",
            f"Combination {rank} · {z['event_frames']:,} / {z['sample_size']:,} observations fully missed across {z['events']:,} events. Try ‘Open event 1’.",
        )
    if not re.search(r"事件|长尾|\bevents\b|long.tail", q, re.I):
        return None
    values = {}
    text = re.sub(r"[\s，,。]", "", q.lower())

    def take(pattern):
        nonlocal text
        hit = re.search(pattern, text)
        if hit:
            text = text[: hit.start()] + text[hit.end() :]
        return hit

    if take(r"整个验证集|全部验证集|全验证集|全量|全序列|fullvalidation"):
        values["whole"] = True
    ident = take(r"rangeproto|baseline")
    if ident:
        values["model"] = ident[0]
    hits = []
    for alias, name in (
        ("行人|pedestrian|person", "pedestrian"),
        ("自行车|bicycle", "bicycle"),
        ("汽车|轿车|car", "car"),
    ):
        if take(alias):
            hits.append(name)
    if hits:
        values["category"] = ",".join(hits)
    tags = []
    for alias, name in (
        ("夜间|夜晚|night", "night"),
        ("雨天|雨夜|雨中|rain", "rain"),
        ("路口|intersection", "intersection"),
        ("左侧", "left"),
        ("右侧", "right"),
        ("自车转向|转弯", "turning"),
        ("密集交通|车流密集", "busy"),
        ("附近有车|靠近车辆", "near_vehicle"),
        ("横向移动", "lateral"),
    ):
        if take(alias):
            tags.append(name)
    if "雨夜" in q and "night" not in tags:
        tags.append("night")
    if tags:
        values["tags"] = tags
    if take("前方"):
        values["front"] = True
    m = take(r"(\d+)[-到至–](\d+)(?:米|m)")
    if m:
        values.update(min_distance=int(m[1]), max_distance=int(m[2]))
    m = take(r"(?:每帧)?(?:最多|至多|不超过)(\d+)(?:个)?(?:真值)?点")
    if m:
        values["max_points"] = int(m[1])
    m = take(r"(?:每帧)?(?:最少|至少)(\d+)(?:个)?(?:真值)?点")
    if m:
        values["min_points"] = int(m[1])
    m = take(r"(\d+)(?:米|m)以?内")
    if m:
        values["max_distance"] = int(m[1])
    m = take(r"(?:连续)?(?:至少)?(\d+)帧")
    if m:
        values["minimum"] = int(m[1])
    if take(r"(?:连续)?(?:完全漏分|全漏|完全漏检|漏检|漏分)|sustainedmiss"):
        values["codes"] = [11] if "连续" in q or "sustained" in q or m else [1]
    if take("按持续时间(?:降序|排序)?|最长|byduration"):
        values["order"] = "span"
    elif take("按漏分点数(?:降序|排序)?"):
        values["order"] = "errors"
    text = re.sub(
        "帮我|请|给我|归并|统计|找出|查找|分析|查询|显示|筛选|去重|失效|的|或|和|全部|所有|list|find",
        "",
        text,
    )
    if text in ("发现长尾组合", "长尾组合", "长尾", "发现长尾", "discoverlongtail", "longtail"):
        from . import conditions

        result = run(ds, "discover", page=page, **values)
        info = result["summary"]
        labels = conditions.EN if en else conditions.LABELS
        lines = [
            t(
                f"共 {info['cohort_observations']:,} 个实例帧，筛出 **{info['candidates']} 个长尾组合**，其中 {info['replicated']} 个通过留出场景检验。",
                f"{info['cohort_observations']:,} observations, **{info['candidates']} candidates**, {info['replicated']} replicated in held-out scenes.",
            )
        ]
        for i, v in enumerate(result["results"][:3], 1):
            name = " × ".join(labels[k] for k in v["conditions"].split(","))
            lines.append(
                f"{i}. {v['category']} · {name}　"
                + t(
                    f"全漏 {v['all_missed']} / {v['observations']} 次，较同类其余观测 {v['gap_pp']:+.1f} 个百分点。",
                    f"{v['all_missed']} / {v['observations']} fully missed, {v['gap_pp']:+.1f} pp vs rest of class.",
                )
            )
        if ds == "semantickitti":
            lines.append(
                t(
                    "只有一条序列，按 100 帧分块，仅供排查。",
                    "One sequence only. 100-scan blocks are exploratory.",
                )
            )
        if ds == "waymo":
            lines.append(t("实例由聚类与位姿关联估计。", "Estimated identities."))
        if result["results"]:
            lines.append(
                t(
                    "按发现集排序，可继续说「打开第 1 个长尾组合」。",
                    "Ranked on discovery data. Try ‘Open combination 1’.",
                )
            )
        return "\n\n".join(lines)
    if text not in ("事件", "events"):
        return None
    out = run(ds, "events", page=page, **values)
    z = out["summary"]
    evidence = (
        t("样本不足或覆盖不全", "Limited support or coverage")
        if z["evidence_status"] != "supported"
        else t("达到样本门槛", "Support gates met")
    )
    lines = [
        f"**{out['model']}** · {out['coverage']['ok']:,} / {out['expected']:,} " + t("帧", "scans"),
        t(
            f"**{z['events']:,} 个事件**，涉及 {z['targets']:,} 个目标，去重漏分 {z['missed']:,} 点。",
            f"**{z['events']:,} events**, {z['targets']:,} objects and {z['missed']:,} unique missed points.",
        ),
        t(
            f"{z['sample_size']:,} 个实例帧，{z['units']} 个统计单元。",
            f"{z['sample_size']:,} observations · {z['units']} sampling units. ",
        )
        + evidence,
    ]
    if ds == "waymo":
        lines.append(
            t(
                "目标由聚类和位姿关联估算。",
                "Object identities estimated from clusters and poses.",
            )
        )
    for i, v in enumerate(out["results"][:3], 1):
        lines.append(
            f"{i}. {v['category']} · {v['scene']} · {v['first']}–{v['last']} · "
            + t(
                f"最差帧 {v['focus']}，漏分 {v['errors']:,} 点",
                f"worst scan {v['focus']}, {v['errors']:,} misses",
            )
        )
    unknown = set(values.get("tags", [])).intersection({"rain", "night", "intersection"}) - set(
        out["provenance"].get("environment_sources", {})
    )
    if unknown:
        lines.append(
            t("没有匹配的环境标签，实际情况未知。", "Environment not tagged. Conditions unknown.")
        )
    if z["events"]:
        lines.append(
            t(
                "可继续说「打开第 1 个事件的最差帧」或「查看当前事件证据」。",
                "Try ‘Open event 1’.",
            )
        )
    return "\n\n".join(lines)
