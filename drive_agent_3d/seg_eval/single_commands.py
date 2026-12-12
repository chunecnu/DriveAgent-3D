"""Deterministic shortcuts. Custom filters go to the typed agent tools."""

import re
import streamlit as st
from .single_agent import ACTIVE, LAST, analyze, inspect_rank
from .single_index import DS
from .report import fmt

LEAD = r"(?:(?:分割评测\s*)?单模型(?:分析|评测|诊断)?|seg solo)\s*"
ACTIONS = {
    "report": "完整报告|完整分析|综合分析|报告|badcase|report",
    "overview": "总览|概览|overview|summary",
    "distance": "距离|按距离|距离分析|distance",
    "density": "点数|按点数|密度|density",
    "joint": "联合分析|交叉分析|距离密度|距离×密度×错分类别|距离×点数×错分类别|距离×点云密度×错分类别|joint",
    "confusions": "混淆|误分方向|误分去向|错分去向|confusions",
    "miss": "连续漏分|连续漏检|连续完全漏检|连续完全漏分|miss",
    "dense": "高密度漏分|高密度漏检|dense",
    "flicker": "时序闪烁|闪烁|flicker",
    "worst_frames": "最差帧|worst frames",
    "boundary": "边界|boundary",
    "features": "置信度|高置信错误|特征|原型|features|confidence",
}
VIEWS = {v: k for k, values in ACTIONS.items() for v in values.split("|")}
FOLLOW = r"(打开|回放|查看)第\s*(\d+)\s*(?:名|个)(?:案例)?[。！]?"


def is_shortcut(command):
    return bool(re.match(LEAD, command, re.I) or re.fullmatch(FOLLOW, command))


def table(labels, rows, keys):
    if not rows:
        return ""
    lines = [labels, "|".join("---" for _ in keys)]
    lines += [
        "|".join(
            f"{row[k]:06d}" if k in ("first", "last", "frame", "worst") else fmt(row[k])
            for k in keys
        )
        for row in rows
    ]
    return "\n".join(lines)


def text(data, view, en):
    sc = data["scope"]
    p = data["parts"]

    def label(zh, eng):
        return eng if en else zh

    lines = [
        f"**SemanticKITTI 08 · {sc['model']}**  \n{sc['category']} · {sc['first']:06d}–{sc['last']:06d} · {sc['valid_scans']:,} "
        + label("帧", "scans")
    ]
    if sc.get("missing_scans"):
        lines.append(
            label(
                "缺少真值或预测的 {} 帧已排除并断开连续片段。",
                "Excluded {} scans without paired GT and prediction, breaking temporal continuity.",
            ).format(sc["missing_scans"])
        )
    if sc.get("instance"):
        lines[0] += f" · ID {sc['instance']}"
    if "single_overview" in p:
        overall = p["single_overview"][0]
        c = next(r for r in p["single_classes"] if r["category"] == sc["category"])

        def pct(v):
            return "—" if v is None else f"{v:.2f}%"

        lines.append(
            label("全类", "Global")
            + f" mIoU **{pct(overall['miou'])}** · {sc['category']} IoU **{pct(c['iou'])}**  \n"
            + label("召回率 ", "Recall ")
            + pct(c["recall"])
            + " · "
            + label("精确率 ", "Precision ")
            + pct(c["precision"])
            + f" · FN {c['fn']:,} · FP {c['fp']:,}"
        )
        weakest = sorted(
            (r for r in p["single_classes"] if r["iou"] is not None and r["gt"]),
            key=lambda r: r["iou"],
        )[:3]
        if weakest:
            lines.append(
                label(
                    "**有真值的类别中 IoU 最低的三类**",
                    "**Lowest IoU among classes with GT**",
                )
                + "\n\n"
                + table(
                    label(
                        "类别|真值点|IoU (%)|召回率 (%)", "Class|GT|IoU (%)|Recall (%)"
                    ),
                    weakest,
                    ["category", "gt", "iou", "recall"],
                )
            )
    if "single_destinations" in p:
        wrong = [
            r for r in p["single_destinations"] if r["destination"] != sc["category"]
        ]
        if wrong:
            lines.append(
                label(
                    "**漏分去向**  占该类别全部漏分点的比例",
                    "**Wrong destinations**  Share of missed points",
                )
                + "\n\n"
                + table(
                    label("预测为|漏分点|占比 (%)", "Predicted|FN|Share (%)"),
                    wrong[:5],
                    ["destination", "points", "error_share"],
                )
            )
        else:
            lines.append(
                label(
                    "该范围内没有该类别的漏分点。", "No missed points for this class."
                )
            )
    if view == "report":
        stats = p["single_search"]
        lines.append(
            label(
                "**完全漏分与时序闪烁** · 片段数 / 去重实例数",
                "**Complete misses and flicker** · Segments / unique IDs",
            )
        )
        for row, title in zip(
            stats,
            [
                label("连续全漏", "Sustained misses"),
                label("高密度全漏", "Dense misses"),
                label("命中闪烁", "Flicker"),
            ],
        ):
            lines.append(f"{title}　**{row['segments']} / {row['instances']}**")
        if p["single_miss"]:
            lines.append(
                label(
                    "按连续全漏时长排名。用「单模型分析 第1名 回放」打开首例。",
                    "Ranked by sustained miss duration. Use seg solo #1 replay to open the first.",
                )
            )
            lines.append(
                table(
                    label(
                        "排名|ID|起始|结束|漏分|主要去向",
                        "Rank|ID|Start|End|FN|Main error",
                    ),
                    p["single_miss"][:3],
                    ["rank", "instance", "first", "last", "fn", "main_wrong"],
                )
            )
        if "diagnostic" in data:
            h = data["diagnostic"]
            lines.append(
                label(
                    "另附独立单视图诊断。最大预测概率 ≥95% 的漏分点有 {:,} 个。",
                    "Separate single-view diagnosis attached. {:,} misses with probability ≥95%.",
                ).format(h["confident_errors"])
            )
        elif sc["category"] == "person":
            lines.append(
                label(
                    "本次只包含归档评测。置信度与原型诊断需本机单视图缓存。",
                    "Archive only. Confidence and prototypes require a local single-view cache.",
                )
            )
    if view == "overview":
        lines.append(
            label(
                "已附逐类、距离和混淆统计。试试「单模型分析 行人 联合分析」或「单模型分析 行人 连续漏分」。",
                "Full breakdown attached. Try seg solo person joint or seg solo person miss.",
            )
        )
    if view == "distance":
        lines.append(
            table(
                label(
                    "距离 (m)|真值点|精确率 %|召回率 %|IoU %|漏分点",
                    "Range (m)|GT|Precision %|Recall %|IoU %|FN",
                ),
                p["single_distance"],
                ["band", "gt", "precision", "recall", "iou", "fn"],
            )
        )
    if view == "density":
        lines.append(
            table(
                label(
                    "点数|帧次|全漏帧次|全漏率 %|点召回 %",
                    "Points|Obs.|Missed|Miss %|Recall %",
                ),
                p["single_density"],
                [
                    "points_per_instance",
                    "observations",
                    "missed_frames",
                    "miss_rate",
                    "recall",
                ],
            )
        )
    if view == "joint":
        rows = p["single_joint"]
        lines.append(
            label(
                "**完全漏分率 (%)** · 按实例中心水平距离和单帧真值点数分组。括号内是实例帧次。",
                "**Complete miss rate (%)** · Median XY range and GT count. Observations in parentheses.",
            )
        )
        sizes = list(dict.fromkeys(r["points_per_instance"] for r in rows))
        grid = []
        for band in dict.fromkeys(r["band"] for r in rows):
            subset = [r for r in rows if r["band"] == band]
            if any(r["observations"] for r in subset):
                grid.append(
                    dict(
                        band=band,
                        **{
                            r[
                                "points_per_instance"
                            ]: f"{r['miss_rate']:.1f} ({r['observations']})"
                            if r["observations"]
                            else "—"
                            for r in subset
                        },
                    )
                )
        lines.append(table("m|" + "|".join(sizes), grid, ["band", *sizes]))
        top = sorted((r for r in rows if r["fn"]), key=lambda r: -r["fn"])[:4]
        if top:
            lines.append(
                label("**漏分点数最多的分组**", "**Groups with the most misses**")
                + "\n\n"
                + table(
                    label(
                        "距离 (m)|点数|漏分|主要去向|该去向点数",
                        "Range (m)|Points|FN|Top error|Count",
                    ),
                    top,
                    ["band", "points_per_instance", "fn", "main_wrong", "main_count"],
                )
            )
        lines.append(
            label(
                "小样本组需谨慎解读。导出 HTML 可查看完整热力图和各组漏分去向。",
                "Check sample sizes. Export HTML for a heatmap and all wrong labels.",
            )
        )
    if view == "confusions":
        lines.append(
            table(
                label("误检来源|点数|占误检 (%)", "FP source|Points|Share (%)"),
                p["single_fp"][:5],
                ["source_class", "points", "fp_share"],
            )
        )
    if view == "worst_frames":
        lines.append(
            table(
                label("扫描|GT|IoU %|漏分|误检", "Scan|GT|IoU %|FN|FP"),
                p["single_frames"],
                ["frame", "gt", "iou", "fn", "fp"],
            )
        )

    if "single_search" in p and view != "report":
        stats = p["single_search"][0]
        condition = {
            "miss": label(
                "每帧 ≥20 点，连续 ≥3 帧无命中",
                "≥20 points per scan, ≥3 scans without a hit",
            ),
            "dense": label(
                "每帧 >100 点且无命中，按片段漏分点数排序",
                ">100 points per scan, zero hits, ranked by FN",
            ),
            "flicker": label(
                "每帧 ≥20 点，连续 ≥3 帧，命中与未命中切换 ≥2 次",
                "≥20 points per scan, ≥3 consecutive scans, ≥2 hit/no-hit switches",
            ),
        }[view]
        lines.append(
            condition
            + "  \n"
            + label(
                "匹配 **{}** 段，涉及 **{}** 个实例。",
                "**{}** segments, **{}** distinct instances.",
            ).format(stats["segments"], stats["instances"])
        )
        if p["single_cases"]:
            lines.append(
                table(
                    label(
                        "排名|ID|起始|结束|帧数|漏分|主要去向",
                        "Rank|ID|Start|End|Scans|FN|Main error",
                    ),
                    p["single_cases"][:5],
                    ["rank", "instance", "first", "last", "count", "fn", "main_wrong"],
                )
            )
            lines.append(
                label(
                    "输入「单模型分析 第1名 回放」查看漏分点，或用「单模型分析 第1名 详情」查看逐帧结果。",
                    "Try seg solo #1 replay or seg solo #1 timeline.",
                )
            )
    if "single_track" in p:
        r = p["single_track"][0]
        lines.append(
            label(
                "真值点 {:,} · 漏分 {:,} · 命中状态切换 {} 次。",
                "GT {:,} · FN {:,} · hit status changed {} times.",
            ).format(r["gt"], r["fn"], r["flips"])
        )
        if view == "replay":
            lines.insert(
                1,
                label(
                    "已定位到扫描 **{:06d}**。灰色背景上仅高亮该实例的漏分点，案例内共 **{:,}** 点。",
                    "Focused **{:06d}**. Only this instance’s missed points are highlighted on gray, **{:,}** in the case.",
                ).format(sc["focus"], sc["highlighted"]),
            )
        if sc.get("destination"):
            lines.append(
                label("本次只标出误分为 ", "Filtered to misses predicted as ")
                + sc["destination"]
            )
    if view == "boundary":
        rows = [
            dict(
                r,
                region=label("近边界", "Near")
                if r["region"] == "near"
                else label("内部", "Interior"),
            )
            for r in p["single_boundary"]
        ]
        lines.append(
            label(
                "近边界指 0.2 米内存在其他有效真值类别的点。",
                "Boundary means another valid GT class within 0.2 m.",
            )
        )
        lines.append(
            table(
                label(
                    "区域|真值点|漏分点|召回 %|主要去向",
                    "Region|GT|FN|Recall %|Top error",
                ),
                rows,
                ["region", "gt", "fn", "recall", "main_wrong"],
            )
        )
    if view == "features":
        head = p["probe"][0]
        lines.append(
            label(
                "**独立单视图推理** · 种子 42，单独统计真值行人点。与归档预测一致率 {:.2f}%。",
                "**Independent single view** · Seed 42, GT person points. Archive agreement {:.2f}%.",
            ).format(head["archive_agreement"])
        )
        lines.append(
            label(
                "最大类别概率 ≥ {:.0%} 且判错的点有 {:,} 个，共漏分 {:,} 点。",
                "At max probability ≥ {:.0%}, {:,} errors out of {:,} total misses.",
            ).format(sc["confidence_cutoff"], head["confident_errors"], head["misses"])
        )
        lines.append(
            table(
                label(
                    "分组|点数|行人概率|行人原型|背景最大|余量",
                    "Group|Points|P(person)|Person cos|Best bg|Margin",
                ),
                p["feature_groups"][:4],
                ["group", "points", "true_prob", "person_sim", "bg_sim", "margin"],
            )
        )
        lines.append(
            label(
                "余量为行人原型相似度减最强异类相似度，仅反映关联。",
                "Margin is person cosine minus best other cosine. Associations only.",
            )
        )
        gates = p.get("person_gates")
        if gates and all(
            r["supporting_scenes"] < r["required_scenes"] and r["residual_weight"] == 0
            for r in gates
        ):
            support = ", ".join(str(r["supporting_scenes"]) for r in gates)
            lines.append(
                label(
                    "各距离锚点有效训练场景数为 {}，均低于门槛 {}。本轮行人距离残差权重全为 0，重建时回退到全局原型。推理由分类头输出，不能据此认定漏分原因。",
                    "Anchor supports {} are below {} required scenes. All person residual weights are zero in this checkpoint. The classifier makes predictions, so this alone cannot explain misses.",
                ).format(support, gates[0]["required_scenes"])
            )
    return "\n\n".join(x for x in lines if x)


def run(command, ds, en):
    raw = command.strip()
    follow = re.fullmatch(FOLLOW, raw)
    if follow:
        if (
            ds != DS
            or not st.session_state.get(ACTIVE)
            or not st.session_state.get(LAST)
        ):
            return None
        action = "timeline" if follow[1] == "查看" else "replay"
        return text(inspect_rank(int(follow[2]), action), action, en)
    if not re.match(LEAD, raw, re.I):
        return None
    if ds != DS:
        return (
            "Open SemanticKITTI first."
            if en
            else "请先切换至 SemanticKITTI，再查询序列 08 的单模型结果。"
        )
    q = re.sub(LEAD, "", raw, count=1, flags=re.I).lower().strip(" 。！!，,")
    q = re.sub(r"\s+", " ", q)
    q = re.sub(r"bad\s+case", "badcase", q)
    q = re.sub(
        r"\s*(?:导出|下载|export|download)\s*(?:为|as)?\s*(?:html|excel|xlsx|csv|json)?[。！]?$",
        "",
        q,
    ).strip()
    q = re.sub(
        r"^(?:semantickitti\s*)?(?:08\s*)?(?:litept-s\s*·?\s*)?(?:rangeproto\s*)?",
        "",
        q,
    )
    rank = re.fullmatch(
        r"(?:第|#)\s*(\d+)\s*(?:名|个案例)?\s*(详情|回放|打开|时序|边界|置信度|原型|特征|replay|timeline|features|boundary)(?:\s*前后\s*(\d+)\s*帧)?(?:\s+(?:只看|误分为|to)\s*([\w-]+))?",
        q,
    )
    if rank:
        action = {
            "详情": "timeline",
            "时序": "timeline",
            "回放": "replay",
            "打开": "replay",
        }.get(rank[2], VIEWS.get(rank[2], rank[2]))
        if (rank[3] or rank[4]) and action != "replay":
            return None
        return text(
            inspect_rank(
                int(rank[1]), action, context=int(rank[3] or 0), destination=rank[4]
            ),
            action,
            en,
        )
    if q in VIEWS:
        category, action = "person", VIEWS[q]
    elif not q:
        category, action = "person", "overview"
    else:
        category, _, action = q.partition(" ")
        if action and action.strip() not in VIEWS:
            return None
        action = VIEWS.get(action.strip(), "overview")
        from ..semantickitti_errors import CLASS_ALIASES

        if category not in CLASS_ALIASES and category not in (
            *CLASS_ALIASES.values(),
            "pedestrian",
        ):
            return None
    return text(
        analyze(
            action,
            category,
            limit=100 if action in ("miss", "dense", "flicker") else 10,
        ),
        action,
        en,
    )
