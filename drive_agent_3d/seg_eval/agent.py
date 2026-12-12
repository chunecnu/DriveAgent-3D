"""Session-scoped, bounded access to paired segmentation results. No paths or raw inputs in tool output."""

import sqlite3
from functools import wraps
from subprocess import TimeoutExpired
from typing import Literal

import streamlit as st
from agents import function_tool

from ..public_site import public_site
from .queries import (
    category_name,
    compare,
    inspect,
    model_name,
    scene_name,
    search,
    selected,
)
from .receipts import record
from .study import comparisons, require_access, study

Dataset = Literal["nuscenes", "semantickitti", "waymo"]
View = Literal[
    "summary",
    "distance",
    "density",
    "density_distance",
    "opposite",
    "confusions",
    "worst_scenes",
    "worst_frames",
    "recall_frames",
    "recall_scenes",
    "new_frames",
]
Mode = Literal[
    "drop", "low_recall", "miss", "new_miss", "changed", "improved", "flicker"
]
Diagnostic = Literal["boundary", "temporal", "confidence", "features", "camera"]
GUIDANCE = (
    "每次分割评测工具成功会附可选导出，支持 Excel、HTML、CSV、JSON。无需向用户索要路径或编造链接。"
    "做点云分割的验证集分析、跨场景退化、按距离或实例点数分组、IoU上升但召回下降(opposite)，调用 compare_segmentation。"
    "自动挖掘连续实例的漏分、退化和闪烁用 mine_segmentation_cases，追问第几名可传 case_rank 给 inspect_segmentation_case。"
    "只有明确播放、定位或高亮时才使用原页面工具。全验证集不传 scene，帧号 nuScenes 从1开始，其他从0开始。"
    "默认 A=LitePT-S Baseline，B=LitePT-S RangeProto。差值 B−A，drop 是 A−B，分数已为百分数。"
    "分组保留分母，未定义不得报为零，当前页面的单视图结果与归档分开。Waymo 实例仅为聚类关联估计。"
    "边界是半径内有异类标注点的近似，投影不保证可见，原型相关性不能证明原因。"
    "只有用户明确要求才执行本地推理或保存案例集，其他请求优先读缓存。"
)


def error_reply(error):
    if isinstance(error, PermissionError):
        return {
            "error": "This analysis requires the workstation or a paired Waymo browser."
        }
    if isinstance(error, ValueError) and not any(c in str(error) for c in ("/", "\\")):
        return {"error": str(error)[:220]}
    if isinstance(error, BlockingIOError):
        return {"error": "GPU is busy. Retry later."}
    return {
        "error": "Analysis unavailable. Verify the local archives, weights and evaluation index."
    }


def guarded(fn):
    @wraps(fn)
    async def safe(*args, **kwargs):
        try:
            return await fn(*args, **kwargs)
        except (
            ValueError,
            OSError,
            KeyError,
            RuntimeError,
            TimeoutExpired,
            sqlite3.Error,
        ) as ex:
            return error_reply(ex)

    return function_tool(safe)


def remember(result):
    ds = result["run"]["dataset"]
    st.session_state["seg_eval_last_" + ds] = result


def last_search(dataset):
    require_access(dataset)
    data = st.session_state.get("seg_eval_last_" + dataset)
    if not data or not data.get("cases"):
        raise ValueError("Mine cases for this dataset first.")
    return data


def check_search(s, data):
    if (
        s.meta["revision"] != data["run"]["revision"]
        or s.meta["models"] != data["run"]["models"]
    ):
        raise ValueError("Case index or model order changed. Run mining again.")


@guarded
async def compare_segmentation(
    dataset: Dataset,
    view: View = "summary",
    category: str | None = None,
    scene: str | None = None,
    first: int | None = None,
    last: int | None = None,
    models: list[str] | None = None,
    band: int | None = None,
    wrong: str | None = None,
    limit: int = 10,
) -> dict:
    """Validation archives. Models in A,B order, null defaults to LitePT-S. Null scene means all.
    summary, distance and confusions accept inclusive first,last. Bands start at 0 for 0,10,20,30,40,50,70 m.
    density by instance size. opposite = IoU up but recall down by scene. worst ranks IoU change, recall ranks recall change.
    new_frames orders by newly missed points of the category, optionally filtered by wrong destination.
    """
    pair = selected(dataset, models)
    choices = comparisons(dataset)
    if pair not in choices:
        return dict(error="Pair has no completed index.", available=choices)
    with study(dataset, pair) as s:
        result = compare(
            s,
            view,
            category,
            scene,
            start=first,
            end=last,
            band=band,
            wrong=wrong,
            limit=min(limit, 20),
        )
        record(view, result)
        return result


@guarded
async def mine_segmentation_cases(
    dataset: Dataset,
    categories: list[str],
    scene: str | None = None,
    mode: Mode = "drop",
    minimum_frames: int = 3,
    front: bool = False,
    radius_m: float | None = None,
    minimum_points: int = 1,
    maximum_points: int | None = None,
    recall_below_percent: float = 30,
    sort: Literal["severity", "duration", "new"] = "severity",
    limit: int = 5,
    models: list[str] | None = None,
    deduplicate: bool = True,
) -> dict:
    """Mine consecutive observations of the same object. drop = B worse than A in every frame.
    miss = B completely misses, new_miss requires some A hits too. flicker compares dominant classes.
    Use front and radius together for a forward semicircle. Remembers the ranked cases per dataset.
    """
    if not 1 <= len(categories) <= 10 or limit < 1:
        raise ValueError("Select categories and a positive limit.")
    with study(dataset, selected(dataset, models)) as s:
        data = search(
            s,
            categories,
            scene,
            limit=min(20, limit),
            mode=mode,
            threshold=recall_below_percent,
            min_points=minimum_points,
            max_points=maximum_points,
            minimum=minimum_frames,
            front=front,
            radius=radius_m,
            sort=sort,
            deduplicate=deduplicate,
        )
        remember(data)
        record("cases", data)
        return data


def examine(
    dataset,
    kind,
    scene=None,
    frame=None,
    category=None,
    instance=None,
    case_rank=None,
    models=None,
    threshold=None,
    radius=0.2,
    compute=False,
):
    previous = None
    if case_rank is not None:
        previous = last_search(dataset)
        if not 1 <= case_rank <= len(previous["cases"]):
            raise ValueError("Case rank outside last selection.")
        c = previous["cases"][case_rank - 1]
        frame = c["worst"] if frame is None else frame
        if models is None:
            models = previous["run"]["models"]
    with study(dataset, selected(dataset, models)) as s:
        if previous:
            check_search(s, previous)
            if any(
                value is not None and value != c[key]
                for value, key in (
                    (scene_name(s, scene), "scene"),
                    (category_name(dataset, category), "category"),
                    (instance, "instance"),
                )
            ):
                raise ValueError(
                    "Rank conflicts with requested target. Omit explicit target or omit rank."
                )
            scene, category, instance = c["scene"], c["category"], c["instance"]
        if threshold is None:
            threshold = 0.5 if kind == "temporal" else 0.95
        out = inspect(
            s,
            scene,
            frame,
            category,
            instance,
            kind=kind,
            threshold=threshold,
            radius=radius,
            compute=compute,
        )
        record(kind, out)
        if kind == "temporal":
            rows = out.pop("frames")
            focus = (
                min(range(len(rows)), key=lambda i: abs(rows[i]["n"] - frame))
                if frame is not None
                else 0
            )
            lo = max(0, min(focus - 4, len(rows) - 10))
            out.update(
                observations=len(rows),
                first=rows[0]["n"],
                last=rows[-1]["n"],
                window=[
                    {
                        k: r[k]
                        for k in (
                            "n",
                            "points",
                            "distance",
                            "recall_a",
                            "recall_b",
                            "major_a",
                            "major_b",
                            "added",
                            "fixed",
                        )
                    }
                    for r in rows[lo : lo + 10]
                ],
            )
            for side in ("a", "b"):
                out[side]["recoveries"] = len(out[side]["recovery_s"])
                out[side]["recovery_s"] = out[side]["recovery_s"][:20]
        return out


def evaluate_cases(
    dataset, candidates, count=5, reference="b", save=False, suite_id=None
):
    from .regression import freeze, load_suite, retest, save_suite

    require_access(dataset)
    if public_site() and (save or suite_id is not None):
        raise PermissionError("Private suites only.")
    if not 1 <= len(candidates) <= 5 or not 1 <= count <= 20:
        raise ValueError("Use 1–5 models and 1–20 cases.")
    models = [model_name(dataset, m) for m in candidates]
    if len(set(models)) != len(models):
        raise ValueError("Choose distinct candidates.")
    cases = None
    if suite_id is not None:
        blob = load_suite(suite_id)
    else:
        data = last_search(dataset)
        cases = data["cases"][:count]
        if sum(c["count"] for c in cases) > 150:
            raise ValueError(
                "Over 150 observations. Reduce the case count or run a local batch."
            )
        with study(dataset, data["run"]["models"]) as s:
            check_search(s, data)
            blob = freeze(s, cases)
    results = []
    detail = []
    for m in dict.fromkeys(models):
        r = retest(blob, m, reference, expected_dataset=dataset)
        detail.append(r)
        r = r.copy()
        rows = r.pop("observations")
        r["largest_new"] = sorted(
            [x for x in rows if x.get("new")], key=lambda x: -x["new"]
        )[:3]
        results.append(r)
    if save and not suite_id:
        suite_id = save_suite(blob)
    if cases is not None:
        record("cases", dict(data, cases=cases))
    record("retest", dict(dataset=dataset, suite_id=suite_id, results=detail))
    return dict(suite_id=suite_id, results=results)


def agent_tools(prompt):
    request = prompt.casefold()
    explicit_compute = any(
        x in request
        for x in (
            "运行",
            "推理",
            "重跑",
            "重新算",
            "gpu",
            "run probe",
            "recompute",
            "新算",
        )
    )
    explicit_save = any(
        x in request for x in ("保存", "冻结", "存为", "freeze", "save")
    )

    @guarded
    async def inspect_segmentation_case(
        dataset: Dataset,
        kind: Diagnostic,
        scene: str | None = None,
        frame: int | None = None,
        category: str | None = None,
        instance: str | None = None,
        case_rank: int | None = None,
        models: list[str] | None = None,
        threshold: float | None = None,
        boundary_radius_m: float = 0.2,
        run_local_inference: bool = False,
    ) -> dict:
        """Use one-based case_rank from last mining and omit target, or give scene, frame, category and optional instance.
        Temporal requires an instance, reports its full timeline summary and a short detail window.
        Threshold probability 0–1, defaults to .5 temporal, .95 confidence. Camera returns projection counts only.
        Confidence and features are separate local one-view probes. Run missing probes only on explicit user request.
        """
        if run_local_inference and (not explicit_compute or public_site()):
            raise PermissionError("Local inference only.")
        if not 0.01 <= boundary_radius_m <= 1:
            raise ValueError("Boundary radius must be 0.01–1 m.")
        return examine(
            dataset,
            kind,
            scene,
            frame,
            category,
            instance,
            case_rank,
            models,
            threshold,
            boundary_radius_m,
            run_local_inference,
        )

    @guarded
    async def retest_segmentation_cases(
        dataset: Dataset,
        candidates: list[str],
        count: int = 5,
        reference: Literal["a", "b"] = "b",
        save_suite: bool = False,
        suite_id: str | None = None,
    ) -> dict:
        """Batch retest the last top count mined clips against named prediction archives, or reuse a saved suite ID.
        Reference is the frozen A or B. Save or reopen suites on the workstation only, on explicit request. Online retests are in memory.
        """
        if save_suite and not explicit_save:
            raise ValueError("Only save a suite on explicit request.")
        return evaluate_cases(
            dataset, candidates, count, reference, save_suite, suite_id
        )

    tools = [compare_segmentation, mine_segmentation_cases, inspect_segmentation_case]
    tools.append(retest_segmentation_cases)
    return tools
