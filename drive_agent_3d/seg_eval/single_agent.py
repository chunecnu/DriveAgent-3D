"""An independent, GT-anchored evaluation path for the LitePT-S RangeProto archive."""

import re
from typing import Literal

import streamlit as st

from .agent import guarded
from .queries import category_name
from .receipts import record
from .single_index import DS, NAMES, PERSON, SEQUENCE, single
from .single_metrics import by_size, mine, points, region_detail, timeline, observations
from .single_review import PENDING, plan

LAST = "_sk_rangeproto_cases"
ACTIVE = "_sk_rangeproto_active"
GUIDANCE = (
    "SemanticKITTI 08 的 LitePT-S RangeProto epoch 51 自身与真值比较、单模型 bad case 一律用 analyze_rangeproto。"
    "未指定范围默认整个验证序列，当前窗口要显式传原始帧号 first、last。不要用双模型的配对样本、新增漏分或降幅。"
    "这是固定的模型和序列。如果用户指定其他模型或序列，明确说明范围。完整单模型分析用 report，回放排名对应连续全漏榜。"
    "同一问题涉及多项可分次查。全类总览看 overview，密度与距离及误分去向看 joint，"
    "连续彻底漏分用 miss，指定召回率以下用 low_recall，点数超过100仍全漏用 dense，"
    "闪烁用 flicker，边界用 boundary，单视图特征及高置信错误只用 features。"
    "按排名追问用 inspect_rangeproto_case，不重新筛选。定位、打开或高亮才用 replay。"
    "区分点数、实例帧次、去重实例和片段数。点级距离是三维距离，实例按中位中心水平距离。"
    "报告分母，空分母不当零，严禁从相关性断言原因。分数是百分数，特征概率为0到1。"
    "独立单视图与归档指标分开展示。每次成功结果可选择导出 HTML、Excel、CSV、JSON。"
)
View = Literal[
    "overview",
    "report",
    "distance",
    "density",
    "joint",
    "confusions",
    "boundary",
    "worst_frames",
    "miss",
    "dense",
    "low_recall",
    "flicker",
    "features",
    "timeline",
]
SEARCH = {"miss", "dense", "low_recall", "flicker"}


def intent(prompt):
    """Protect single-model turns from implicit paired defaults, preserving explicit comparisons."""
    if not prompt:
        return False
    p = prompt.lower()
    if re.search(r"nu\s*scenes|waymo|ptv3|spvcnn|最近.{0,4}(车|行人|目标)|逐帧最近", p):
        return False
    if re.search(
        r"单模型|seg solo|single.model|只(?:看|分析|研究|评测|用|考虑).{0,22}rangeproto|不(?:需要|用|要)?.{0,4}(?:对比|比较|基线)|这一个.{0,5}bad\s*case",
        p,
    ):
        return True
    if re.search(
        r"对比|比较|baseline|基线|双模型|退化|提升|降幅|新增|修复|纠正|compare|versus|ptv3|spvcnn",
        p,
    ):
        return False
    if re.search(
        r"距离.{0,6}(密度|点数).{0,8}(错分|误分|联合分析)|高密度.{0,4}漏[检分]", p
    ):
        return True
    if "rangeproto" in p and re.search(
        r"bad\s*case|误分|漏[检分]|召回|弱点|不足|短板|失效|错分|原型|置信度|问题|iou|recall|error",
        p,
    ):
        return True
    return bool(
        st.session_state.get(ACTIVE)
        and re.search(
            r"误分|漏分|漏检|时序|连续|点数|密度|召回|距离|原型|边界|置信|特征|最差|失效|bad\s*case|案例|第.{1,4}[名个]|刚才|闪烁|混淆|错分|实例|回放|case|rank|flicker|feature|confidence|density|distance|recall",
            p,
        )
    )


def scope_for(s, k, lo, hi):
    if not s.lo <= lo <= hi <= s.hi:
        raise ValueError(f"Scan IDs must be within {s.lo}–{s.hi}.")
    valid = s.db.execute(
        "SELECT count(*) FROM scans WHERE n BETWEEN ? AND ? AND status='ok'", (lo, hi)
    ).fetchone()[0]
    if not valid:
        raise ValueError("No predictions with GT in this range.")
    return dict(
        dataset=DS,
        sequence=SEQUENCE,
        model=s.model,
        revision=s.meta["revision"],
        category=NAMES[k],
        first=lo,
        last=hi,
        valid_scans=valid,
        missing_scans=hi - lo + 1 - valid,
        protocol="archive",
    )


def probe(s, scope, uid, cutoff):
    from ..public_site import public_site

    if public_site():
        raise ValueError("置信度与原型特征仅在本机提供。 Workstation access required.")
    from .person_probe import diagnose

    if scope["category"] != "person":
        raise ValueError("The independent feature sample covers GT person only.")
    meta, parts = diagnose(s, scope["first"], scope["last"], uid, cutoff)
    scope.update(meta)
    return parts


def submit(scope, parts):
    full = dict(scope=scope, parts=parts)
    record("single", full)
    st.session_state[ACTIVE] = True
    return full


def analyze(
    view="overview",
    category="person",
    *,
    first=None,
    last=None,
    instance=None,
    min_points=None,
    max_points=None,
    minimum=None,
    low=50.0,
    min_distance=0.0,
    radius=None,
    front=False,
    limit=10,
    unique=False,
    sort=None,
    rank_by="iou",
    cutoff=0.95,
):
    k = NAMES.index(category_name(DS, category))
    if not 1 <= limit <= 100 or (min_points is not None and min_points < 1):
        raise ValueError("Limit must be 1–100 and minimum points must be positive.")
    if view not in SEARCH and (
        max_points is not None
        or minimum is not None
        or radius is not None
        or front
        or min_distance
        or unique
        or sort
        or (min_points is not None and view != "worst_frames")
    ):
        raise ValueError("Instance filters require a case search.")
    if instance is not None and view not in ("timeline", "features", "boundary"):
        raise ValueError(
            "Use timeline, features or boundary to select an individual ID."
        )
    if k >= 8 and view in SEARCH | {"density", "joint", "timeline", "report"}:
        raise ValueError("Choose an instance class (car through motorcyclist).")
    with single() as s:
        lo = s.lo if first is None else first
        hi = s.hi if last is None else last
        scope = scope_for(s, k, lo, hi)
        if instance is not None:
            if not str(instance).isdecimal() or not 1 <= int(instance) <= 65535:
                raise ValueError("Choose a nonzero GT instance ID.")
            instance = str(int(instance))
            scope.update(instance=instance)
        if view == "report":
            return full_report(s, scope, k, lo, hi, cutoff)
        if view in SEARCH:
            filters = dict(
                mode="miss" if view == "dense" else view,
                min_points=max(101, min_points or 1)
                if view == "dense"
                else (20 if min_points is None else min_points),
                max_points=max_points,
                minimum=(1 if view == "dense" else 3) if minimum is None else minimum,
                low=low,
                min_distance=min_distance,
                radius=radius,
                front=front,
                limit=limit,
                unique=unique,
                sort=sort or ("points" if view == "dense" else "duration"),
            )
            totals, rows = mine(s, k, lo, hi, **filters)
            if view != "low_recall":
                filters.pop("low")
            scope["filters"] = {k: v for k, v in filters.items() if v is not None}
            parts = dict(
                single_search=[dict(**totals, returned=len(rows))], single_cases=rows
            )
            st.session_state[LAST] = dict(scope=scope, rows=rows)
        elif view in ("density", "joint"):
            parts = by_size(s, k, lo, hi)
            if view == "density":
                parts = dict(single_density=parts["single_density"])
        elif view == "features":
            parts = probe(s, scope, instance, cutoff)
        elif view == "timeline":
            if not instance:
                raise ValueError("Supply a GT instance ID.")
            parts = timeline(s, k, lo, hi, instance)
        elif view == "boundary" and (instance is not None or k != PERSON):
            parts = dict(single_boundary=region_detail(s, k, lo, hi, instance))
        else:
            if view == "worst_frames":
                if rank_by not in ("iou", "recall", "fn", "fp"):
                    raise ValueError("Unknown ranking.")
                scope["filters"] = dict(
                    rank_by=rank_by, min_points=min_points or 1, limit=limit
                )
            _, parts = points(
                s,
                lo,
                hi,
                k,
                rank=rank_by if view == "worst_frames" else None,
                limit=limit,
                min_points=min_points or 1,
            )
            if view == "overview":
                if k < 8:
                    parts.update(by_size(s, k, lo, hi))
            else:
                names = {
                    "distance": ["single_distance"],
                    "boundary": ["single_boundary"],
                    "confusions": ["single_destinations", "single_fp"],
                    "worst_frames": ["single_frames"],
                }
                if view not in names:
                    raise ValueError("Unknown analysis.")
                parts = {name: parts[name] for name in names[view]}
        return submit(scope, parts)


def full_report(s, scope, k, lo, hi, cutoff):
    """A coherent snapshot. Continuous complete misses own the replay ranking."""
    from ..public_site import public_site

    _, raw = points(s, lo, hi, k, rank="fn", limit=20)
    sizes = by_size(s, k, lo, hi)
    target = raw["single_classes"][k]
    head = raw["single_overview"][0]
    head.update(unknown_id=target["gt"] - sum(r["gt"] for r in sizes["single_density"]))
    groups = {}
    counts = []
    for name, mode, support, minimum, sort in (
        ("single_miss", "miss", 20, 3, "duration"),
        ("single_dense", "miss", 101, 1, "points"),
        ("single_flicker", "flicker", 20, 3, "duration"),
    ):
        summary, rows = mine(
            s,
            k,
            lo,
            hi,
            mode=mode,
            min_points=support,
            minimum=minimum,
            sort=sort,
            limit=100,
        )
        groups[name] = rows
        counts.append(
            dict(
                mode=name.removeprefix("single_"),
                min_points=support,
                minimum=minimum,
                **summary,
                returned=len(rows),
                sort=sort,
            )
        )
    parts = dict(
        single_overview=raw.pop("single_overview"),
        single_target=[target],
        single_search=counts,
        single_joint=sizes.pop("single_joint"),
        single_distance=raw.pop("single_distance"),
        single_density=sizes.pop("single_density"),
        **groups,
        **raw,
        **sizes,
    )
    # Preserve the public archive if the optional private probe is unavailable.
    diagnostics = None
    if k == PERSON and not public_site():
        try:
            info = scope.copy()
            diagnostics = info, probe(s, info, None, cutoff)
        except (OSError, ValueError, KeyError):
            scope["probe_status"] = "unavailable"
    st.session_state[LAST] = dict(scope=scope, rows=groups["single_miss"])
    data = submit(scope, parts)
    if diagnostics:
        report = submit(*diagnostics)
        data["diagnostic"] = report["parts"]["probe"][0]
        data["gates"] = report["parts"].get("person_gates", [])
    return data


def inspect_rank(rank, kind="timeline", context=0, destination=None, cutoff=0.95):
    cached = st.session_state.get(LAST)
    if not cached or not 1 <= rank <= len(cached["rows"]):
        raise ValueError(
            "请先在单模型分析中查询有效的案例排名。 Run a case search first."
        )
    previous = cached["scope"]
    row = cached["rows"][rank - 1]
    lo, hi = row["first"], row["last"]
    uid = row["instance"]
    category = previous["category"]
    k = NAMES.index(category)
    with single() as s:
        if (
            previous["revision"] != s.meta["revision"]
            or previous["model"] != s.model
            or previous["sequence"] != SEQUENCE
        ):
            raise ValueError("The single model snapshot changed. Mine cases again.")
        scope = scope_for(s, k, lo, hi)
        scope.update(instance=uid, rank=rank)
        if kind == "features":
            parts = probe(s, scope, uid, cutoff)
        elif kind == "boundary":
            parts = dict(single_boundary=region_detail(s, k, lo, hi, uid))
        elif kind in ("timeline", "replay"):
            parts = timeline(s, k, lo, hi, uid)
            if kind == "replay":
                dest = category_name(DS, destination)
                focus = row["worst"]
                if dest and dest != category:
                    # A named direction may be absent on the lowest recall scan.
                    j = NAMES.index(dest)
                    focus = max(
                        observations(s, k, lo, hi, uid),
                        key=lambda obs: int(obs["hist"][j]),
                    )["n"]
                active = plan(s, category, uid, lo, hi, focus, context, dest)
                hits = sum(
                    r["points"]
                    for r in parts["single_destinations"]
                    if r["destination"] != category
                    and (dest is None or r["destination"] == dest)
                )
                if not hits:
                    raise ValueError(
                        "该片段没有符合条件的漏分点。No matching errors in this case."
                    )
                scope.update(
                    focus=focus,
                    replay_start=active["start"],
                    replay_stop=active["stop"],
                    highlighted=hits,
                    destination=dest,
                )
                st.session_state[PENDING] = active
        else:
            raise ValueError("Choose timeline, boundary, features or replay.")
        return submit(scope, parts)


def compact(result, view):
    # Full receipts remain available in the browser; only bounded summaries go to the LLM.
    out = dict(scope=result["scope"].copy())
    out["scope"].pop("probe_id", None)
    for key, rows in result["parts"].items():
        if view == "report" and key in (
            "single_miss",
            "single_flicker",
            "single_dense",
            "single_frames",
        ):
            rows = rows[:3]
        if key in ("single_joint", "single_joint_errors") and view in (
            "overview",
            "report",
        ):
            continue
        if key == "single_joint_errors":
            out["cell_errors_by_label"] = [
                (r["band"], r["points_per_instance"], r["destination"], r["points"])
                for r in rows[:200]
            ]
            if len(rows) > 200:
                out["cell_errors_total"] = len(rows)
            continue
        if key == "single_joint":
            out[key] = [
                {
                    k: r[k]
                    for k in (
                        "band",
                        "points_per_instance",
                        "observations",
                        "missed_frames",
                        "miss_rate",
                        "instances",
                        "gt",
                        "recall",
                        "main_wrong",
                        "main_count",
                        "fn",
                    )
                }
                for r in rows
                if r["observations"]
            ]
            continue
        if len(rows) > 20:
            out[key + "_total"] = len(rows)
        out[key] = [
            {k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}
            for r in rows[:20]
        ]
    if "diagnostic" in result:
        out["independent_single_view"] = result["diagnostic"]
        out["person_gates"] = result.get("gates", [])
    return out


@guarded
async def analyze_rangeproto(
    view: View,
    category: str = "person",
    first: int | None = None,
    last: int | None = None,
    instance: str | None = None,
    min_points: int | None = None,
    max_points: int | None = None,
    minimum: int | None = None,
    low: float = 50.0,
    min_distance: float = 0.0,
    radius: float | None = None,
    front: bool = False,
    limit: int = 10,
    unique: bool = False,
    sort: Literal["duration", "points", "severity"] | None = None,
    rank_by: Literal["iou", "recall", "fn", "fp"] = "iou",
    cutoff: float = 0.95,
) -> dict:
    """SemanticKITTI 08, only LitePT-S RangeProto epoch 51 vs GT. Inclusive scan IDs, defaults to whole validation.
    report combines eight checks and makes continuous complete misses the active ranking. overview includes 19 classes. joint: instance XY distance × GT count × wrong prediction, details in export.
    miss: zero correct points throughout >=minimum (3) scans of one ID with >=min_points (20) per scan.
    dense: >100 points, zero hits for >=1 scan. low_recall: strictly below low (%). flicker: >=2 hit/miss switches.
    Only those four searches accept range filters (min_distance to radius inclusive in m), front (x>0), unique,
    sort, max_points, minimum. limit 1–100. worst_frames accepts rank_by and min_points.
    timeline needs instance. boundary radius .2m (100 scans max except global person). features: workstation-only
    separate single-view GT person confidence and prototype probe, cutoff 0..1. No inference or comparison.
    """
    return compact(analyze(**locals()), view)


@guarded
async def inspect_rangeproto_case(
    rank: int,
    kind: Literal["timeline", "boundary", "features", "replay"] = "timeline",
    context: int = 0,
    destination: str | None = None,
    cutoff: float = 0.95,
) -> dict:
    """One-based rank from the last single RangeProto search. replay opens the same GT ID and highlights only
    missed points against grey, optionally restricted to a wrong destination with 0–10 context scans on each side.
    Statistics always cover the original interval. Other modes inspect without changing the view."""
    return compact(inspect_rank(**locals()), kind)


TOOLS = [analyze_rangeproto, inspect_rangeproto_case]
