"""Session-scoped motion queries. No API is required for the explicit shortcuts."""

from dataclasses import replace
import re
from . import motion as mo
from .motion_evidence import evidence


def reset(s):
    for key in (
        "motion_result",
        "motion_rank",
        "motion_clip",
        "motion_at",
        "motion_play",
        "motion_download",
    ):
        s.pop(key, None)
    s["motion_generation"] = s.get("motion_generation", 0) + 1


def set_rank(s, rank):
    out = s["motion_result"]
    if type(rank) != int or not 0 <= rank < len(out["events"]):
        raise ValueError("当前筛选没有这个排名 / Rank outside this selection")
    s.update(
        motion_rank=rank, motion_at=out["events"][rank]["focus"], motion_play=False
    )
    s.pop("motion_clip", None)
    s.pop("motion_download", None)


def install(s, out, index=0):
    reset(s)
    s.update(motion_query=out["query"], motion_result=out)
    if out["events"]:
        set_rank(s, index)


def subset(out, offset, limit):
    if type(offset) != int or offset < 0 or type(limit) != int or not 1 <= limit <= 50:
        raise ValueError("Use offset ≥ 0 and limit 1–50")
    rows = out["events"][offset : offset + limit]
    spec = out["spec"]
    return dict(
        dataset=spec["dataset"],
        model=spec["model"],
        scope={k: spec.get(k) for k in ("scene", "start", "end", "clips", "rules")},
        query=out["query"],
        basis=out["basis"],
        limits_m_s=out["limits"],
        summary=out["summary"],
        events=[dict(rank=i, **e) for i, e in enumerate(rows, offset + 1)],
        next_offset=offset + limit if len(out["events"]) > offset + limit else None,
        definition="Consecutive eligible observations below low recall. Speed is estimated. Behavior tags are cues. Review score is not driving risk.",
    )


def speed_summary(out):
    query = replace(mo.Query(**out["query"]), state="all")
    result = out if out["query"]["state"] == "all" else mo.analyze(out["spec"], query)
    limits = result["limits"]
    totals = {band: [0, 0, 0, 0, 0.0] for band in mo.BANDS}
    for cell in result["grid"]:
        bucket = totals[cell["state"]]
        for index, value in enumerate(
            (
                cell["observations"],
                cell["gt"],
                cell["hits"],
                cell["full_misses"],
                cell["mean_recall"] * cell["observations"],
            )
        ):
            bucket[index] += value
    return {
        "dataset": out["spec"]["dataset"],
        "model": out["spec"]["model"],
        "scope": {
            k: out["spec"].get(k) for k in ("scene", "start", "end", "clips", "rules")
        },
        "query": result["query"],
        "valid_frames": result["summary"]["valid"],
        "expected_frames": result["summary"]["expected"],
        "bands": [
            {
                "state": band,
                "min_speed_m_s": (0, *limits)[i] if i < len(limits) + 1 else None,
                "max_speed_exclusive_m_s": limits[i] if i < len(limits) else None,
                **mo.stats(totals[band]),
                "point_miss_pct": mo.percent(totals[band][1] - totals[band][2], totals[band][1]),
            }
            for i, band in enumerate(mo.BANDS)
        ],
    }


def frame_details(s, out, k, frame):
    case = out["events"][k]
    if type(frame) is not int or not case["run_start"] <= frame <= case["run_end"]:
        raise ValueError("这一帧不在当前目标的连续可见段内。")
    clip = s.get("motion_clip") if k == s.get("motion_rank") else None
    packet = next((p for p in (clip or {}).get("frames", ()) if p["n"] == frame), None)
    if packet is None:
        clip = evidence(out, case, n=frame, radius=1)
        packet = next(p for p in clip["frames"] if p["n"] == frame)
    rows = clip["rows"]
    i = frame - rows[0]["n"]

    errors = {p["n"]: p["errors"] for p in clip["frames"]}

    def stats(row):
        fields = (
            "n",
            "x",
            "y",
            "lateral",
            "longitudinal",
            "ego",
            "state",
            "time",
            "distance",
            "speed",
            "closing",
            "quality",
            "tags",
            "points",
            "hits",
            "recall",
        )
        return {
            **{key: row[key] for key in fields},
            "missed": row["points"] - row["hits"],
            **({"errors": errors[row["n"]]} if row["n"] in errors else {}),
        }

    # Include the original side anchor even if the crossing took several scans.
    neighbors = set(range(max(0, i - 2), min(len(rows), i + 3))) - {i}
    if "cross" in rows[i]["tags"]:
        for j in range(i - 1, -1, -1):
            if rows[j]["x"] <= 0 or rows[j]["ego"] == "turning":
                break
            if abs(rows[j]["y"]) >= mo.CROSS_SIDE_M:
                neighbors.add(j)
                break

    stable = out["query"]["stable"]
    recovery = []
    for interval in clip["recovery"]:
        start, onset = interval["restored"], interval["stable"]
        detail = dict(interval, confirmed=None if onset is None else onset + stable - 1)
        if start is not None and interval["drop"] <= case["last"] and start >= case["first"]:
            offset = start - rows[0]["n"]
            detail["from_restore"] = [
                {k: r[k] for k in ("n", "points", "hits", "recall")}
                for r in rows[offset : offset + 6]
            ]
        recovery.append(detail)

    return {
        "dataset": out["spec"]["dataset"],
        "model": out["spec"]["model"],
        "case": case,
        "rank": k + 1,
        "frame": {
            **stats(rows[i]),
            **{key: packet[key] for key in ("parts", "centroid_shift_m")},
        },
        "nearby_observations": [stats(rows[j]) for j in sorted(neighbors)],
        "trajectory": dict(x="forward m", y="left m", lateral="positive left m/s",
                           side_margin_m=mo.CROSS_SIDE_M,
                           lateral_min_m_s=mo.lateral_min(case["category"])),
        "life": clip["life"],
        "recovery": recovery,
        "stability": dict(required_frames=stable, min_recall_pct=out["spec"]["rules"]["low"]),
        "basis": out["basis"],
    }


def grid_table(data, en=False):
    """Render observed cells from the exact motion query without asking GPT to transcribe them."""
    from .conditions import RANGES, DENSITIES

    edges = (0, *data["speed_edges"])
    bands = {
        band: f"[{lo:g}, {hi:g})" for band, lo, hi in zip(mo.BANDS, edges, edges[1:])
    }
    bands["rapid"] = f"≥{edges[-1]:g}"
    bands["unknown"] = "Unknown" if en else "未知"
    result = [
        "Observed groups · fewer than 30 observations marked * for review only."
        if en else "有观测的分组 · * 表示少于 30 次实例帧观测，仅作样本量提示。",
        "",
        "| Range (m) | Speed (m/s) | GT per target | Observations | GT | Hits | Full misses | Full miss rate | Point recall |"
        if en else "| 水平距离 (m) | 速度 (m/s) | 实例点数 | 观测数 | 真值点 | 命中点 | 全漏次数 | 全漏率 | 点级召回率 |",
        "|:--|:--|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for x in data["grid"]:
        n = x["observations"]
        result.append(
            f'| {RANGES[x["range_bin"]]} | {bands[x["state"]]} | {DENSITIES[x["density_bin"]]} '
            f'| {n}{" ∗" if n < 30 else ""} | {x["gt"]} | {x["hits"]} | {x["full_misses"]} '
            f'| {x["full_miss_pct"]:.2f}% | {x["recall"]:.2f}% |'
        )
    return "\n".join(result)


def grid_brief(data):
    """Use compact rows to preserve every measured cell in the tool response."""
    fields = ("range_bin", "state", "density_bin", "observations", "gt", "hits", "full_misses",
              "full_miss_pct", "recall", "mean_recall")
    cells = data["grid"]
    return {
        "note": "Complete table rendered automatically. Explain key findings only. "
                "Low support marker <30 observations, not a significance test. "
                "Indices zero-based, bins left inclusive, recall values in percent.",
        "distance_edges": data["distance_edges"],
        "speed_edges": data["speed_edges"],
        "point_edges": data["point_edges"],
        "columns": fields,
        "rows": [[x[k] if k not in fields[-3:] else round(x[k], 4) for k in fields] for x in cells],
        "totals": {k: sum(x[k] for x in cells) for k in ("gt", "hits", "full_misses", "missed")},
        "observations": sum(x["observations"] for x in cells),
        "small_groups": sum(x["observations"] < 30 for x in cells),
        "groups": len(cells),
    }


def follow(s, action, rank, offset, limit, *, frame=None, page=None):
    out = s.get("motion_result")
    if not out or out["spec"] != s.get("spec"):
        raise ValueError("请先运行动态目标分析 / Run motion first")
    if action == "motion_page":
        return subset(out, offset, limit)
    if action == "motion_speeds":
        return speed_summary(out)
    if action == "motion_grid":
        return dict(
            grid=out["grid"],
            distance_edges=mo.RANGE,
            point_edges=mo.DENSITY,
            speed_edges=out["limits"],
        )
    k = rank - 1 if type(rank) == int else s.get("motion_rank", 0)
    if not 0 <= k < len(out["events"]):
        raise ValueError("当前筛选没有这个排名 / No such event")
    e = out["events"][k]
    if action == "motion_frame":
        page = page or {}
        anchor = page.get("当前动态事件")
        same_case = anchor == e or (
            anchor is None
            and page.get("视图") == "motion"
            and k == s.get("motion_rank")
        )
        if frame is None:
            frame = page.get("当前帧") if same_case else None
        if frame is None:
            frame = e["focus"]
        return frame_details(s, out, k, frame)
    clip = evidence(out, e, radius=0)
    f = clip["frames"][0]
    if action == "motion_open":
        from .agent import route

        set_rank(s, k)
        s["motion_generation"] += 1
        route(out["spec"]["dataset"], "motion")
    return dict(
        rank=k + 1,
        case=e,
        life=clip["life"],
        recovery=clip["recovery"],
        basis=out["basis"],
        worst={
            k: f[k] for k in ("n", "parts", "centroid_shift_m", "errors", "original")
        },
    )


def ready_evidence(page):
    """Get verified read-only evidence for this turn's exact case and display frame."""
    from ..commands import current_dataset
    from .agent import run, state

    frame = page.get("当前帧")
    case = page.get("当前动态事件")
    rank = page.get("动态案例排名")
    if page.get("视图") != "motion" or type(frame) is not int or not case or type(rank) is not int:
        return {}
    dataset = current_dataset(page)
    s = state(dataset)
    out = s.get("motion_result")
    if (
        not out
        or s.get("spec") != out["spec"]
        or out["spec"]["model"] != page.get("评测模型")
        or s.get("motion_rank") != rank - 1
        or not 1 <= rank <= len(out["events"])
        or out["events"][rank - 1] != case
        or not case["run_start"] <= frame <= case["run_end"]
    ):
        return {}
    proof = {"motion_frame": run(dataset, "motion_frame", rank=rank, frame=frame, page=page)}
    # With a speed filter applied, the whole cohort requires another scan of the
    # index. Let the model request that scan only when the user asks for it.
    if out["query"]["state"] == "all":
        proof["motion_speeds"] = run(dataset, "motion_speeds", page=page)
    return proof


def page_reply(prompt, ds, en):
    from .agent import route, run, state

    speed_question = re.fullmatch(
        r"(?:请问)?(?:这里的|当前的|目标的)?速度(?:是)?(?:如何|怎么|怎样)计算(?:的)?"
        r"|how (?:is|do you) (?:the )?(?:target )?speed (?:calculated|computed|estimate[d]?)",
        prompt,
        re.I,
    )
    high_speed_misses = re.fullmatch(
        r"(?:请|帮我|给我)?(?:把)?高速(?:区间|组|段)?的?漏[分检](?:情况|点)?"
        r"(?:[，, ]*(?:给我)?高亮(?:出来)?)(?:[，, ]*(?:给我)?分析(?:清楚)?)?",
        prompt,
    )
    if not (speed_question or high_speed_misses):
        return None
    s = state(ds)
    out = s.get("motion_result")
    if speed_question:
        if en:
            text = (
                "Target speed is horizontal displacement divided by elapsed time. The tool uses two "
                "observations of the same track 0.4–1.25 s apart, transforms their centers to world "
                "coordinates with the ego poses, and computes speed in m/s. Insufficient history, "
                "invalid poses or implausible jumps are marked unknown. Closing speed measures how "
                "quickly the horizontal distance to the ego vehicle decreases."
            )
        else:
            text = (
                "目标速度按水平位移除以时间计算。系统取同一连续轨迹上相隔 0.4–1.25 秒的两次观测，"
                "用自车位姿把目标中心变换到世界坐标，再取水平位移，单位是 m/s。"
                "历史不足、位姿无效或位置异常跳变时，速度记为未知。"
                "接近速度衡量的是目标到自车的水平距离每秒减少多少。"
            )
        if out and out["spec"] == s.get("spec"):
            category, high = out["query"]["category"], out["limits"][-1]
            text += (
                f" The current `{category}` high-speed bin starts at {high:g} m/s."
                if en
                else f" 页面当前选中 `{category}`，高速区间从 {high:g} m/s 起。"
            )
        return text

    if not out or out["spec"] != s.get("spec"):
        return (
            "Select a class in Motion first."
            if en
            else "请先在「动态目标分析」选一个目标类别。"
        )
    query = replace(mo.Query(**out["query"]), state="rapid")
    out = mo.analyze(s["spec"], query)
    install(s, out)
    route(ds, "motion")
    z = out["summary"]
    head = f"**{query.category} · ≥ {out['limits'][-1]:g} m/s**"
    if not z["observations"]:
        return head + (
            "\n\nNo observations match this speed and the other active filters."
            if en
            else "\n\n当前范围及其他筛选条件下没有符合该速度区间的实例帧。"
        )
    text = head + (
        f"\n\n{z['observations']:,} instance-frame observations · {z['missed']:,}/{z['gt']:,} missed GT points · "
        f"{z['recall']:.2f}% recall · {z['events']:,} low-recall segments."
        if en
        else f"\n\n共 {z['observations']:,} 次实例帧观测，{z['gt']:,} 个真值点中漏分 {z['missed']:,} 个，"
        f"点召回率 {z['recall']:.2f}%，低召回片段 {z['events']:,} 段。"
    )
    if not out["events"]:
        return text + (
            " No segment falls below the current recall threshold."
            if en
            else " 当前筛选下没有低于召回率阈值的片段。"
        )
    e = out["events"][0]
    try:
        worst = run(ds, "motion_evidence", rank=1)["worst"]
    except (OSError, ValueError) as error:
        if isinstance(error, PermissionError):
            raise
        return text + (
            "\n\nThe scan could not be loaded."
            if en
            else "\n\n本次无法载入最差帧点云。"
        )
    labels = " · ".join(f"`{name}` × {count:,}" for name, count in worst["errors"][:3])
    return text + (
        f"\n\nOpened case 1, {e['scene']} · #{e['uid']} · scan {e['focus']:06d}. "
        f"Recall {e['low_recall']:.2f}%. Main missed labels {labels}."
        if en
        else f"\n\n已定位案例 1，{e['scene']} · 实例 {e['uid']} · 第 {e['focus']:06d} 帧。"
        f"该帧召回率 {e['low_recall']:.2f}%，主要漏分去向为 {labels}。"
        "点云「正误对照」用红色显示该实例漏分点。"
    )


def shortcut(prompt, ds, page, en):
    from .agent import run
    from ...model_labels import model_label

    q = prompt.strip()
    open_case = re.fullmatch(
        r"(?:打开动态案例\s*第?\s*|open motion case\s+)(\d+)(?:个|例)?", q, re.I
    )
    if open_case:
        r = run(ds, "motion_open", rank=int(open_case[1]))
        e = r["case"]
        return (
            ("Opened " if en else "已打开 ")
            + f"{e['scene']} · {e['category']} #{e['uid']} · {e['focus']:06d} · "
            + ("recall " if en else "召回率 ")
            + f"{e['low_recall']:.1f}%"
        )
    query = re.fullmatch(
        r"(?:动态目标分析|motion analysis)\s+([\w-]+)(?:\s+([\w-]+))?(?:\s+([\w-]+))?",
        q,
        re.I,
    )
    if not query:
        return None
    aliases = {
        "汽车": "car",
        "行人": "pedestrian",
        "骑行者": "bicyclist",
        "自行车": "bicycle",
        "骑自行车的人": "bicyclist",
    }
    category = aliases.get(query[1], query[1].lower())
    if category not in (*mo.categories(ds), "person", "pedestrian", "bicyclist"):
        return None
    tags = {v: k for k, v in mo.BEHAVIORS.items()}
    states = {"运动": "moving", "静止": "still", "未知": "unknown", "全部": "all"}
    state = behavior = "all"
    for word in query.groups()[1:]:
        if not word:
            continue
        if word in tags or word in mo.BEHAVIORS:
            behavior = tags.get(word, word)
        elif word in states or word in (*mo.BANDS, "moving", "all"):
            state = states.get(word, word)
        else:
            return None
    r = run(
        ds,
        "motion",
        category=category,
        motion_state=state,
        behavior=behavior,
        page=page,
    )
    z = r["summary"]
    text = [
        f"{model_label(r['model'])} · {r['query']['category']} · {z['observations']:,} "
        + ("observations" if en else "次观测")
        + f" · {z['events']:,} "
        + ("low-recall runs" if en else "段低召回")
    ]
    if not z["observations"]:
        text.append(
            "No matching observations." if en else "没有符合条件的观测，无法评估。"
        )
    for e in r["events"]:
        text.append(
            f"{e['rank']}. {e['scene']} · #{e['uid']} · {e['first']}–{e['last']} · "
            + ("worst " if en else "最差帧 ")
            + f"{e['focus']} · {e['low_recall']:.1f}%"
        )
    if ds == "waymo":
        text.append("Estimated track IDs" if en else "Waymo 为估计轨迹 ID。")
    return "\n\n".join(text)
