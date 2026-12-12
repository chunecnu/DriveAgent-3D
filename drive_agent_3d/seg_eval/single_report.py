"""One-model report vocabulary and distance × support matrix."""

from html import escape

LABELS = {
    "single_miss": "连续完全漏分 · 每帧至少 20 点",
    "single_dense": "高密度完全漏分 · 每帧超过 100 点",
    "single_flicker": "时序闪烁 · 每帧至少 20 点",
    "single_target": "目标类别表现",
    "probe_status": "单视图诊断状态",
    "lower": "置信度下界 (%)",
    "dominant_background": "最常见的最近背景原型",
    "prototype_wins": "行人原型胜出率 (%)",
    "rival_matches_prediction": "漏分点最强异类与预测一致率 (%)",
    "person_gates": "行人距离原型权重",
    "anchor_m": "距离锚点 (m)",
    "supporting_scenes": "有效训练场景数",
    "required_scenes": "最低场景数",
    "calibration_epoch": "校准轮次",
    "scene_reliability": "场景可靠度",
    "residual_weight": "距离残差权重",
    "max_cosine_shift": "最大相似度变化",
    "single_overview": "单模型总览",
    "single_classes": "各类别表现",
    "single_distance": "点级距离分段",
    "single_density": "实例点数与漏分",
    "single_joint": "距离 × 点数 × 误分类别",
    "single_joint_errors": "各分组全部漏分去向",
    "single_destinations": "真值点的预测分布",
    "single_fp": "误检点来源",
    "single_frames": "困难帧排名",
    "single_cases": "单模型案例",
    "single_search": "匹配范围",
    "single_track": "实例时序统计",
    "single_timeline": "逐帧明细",
    "single_boundary": "边界与内部",
    "probe": "行人单视图诊断",
    "feature_groups": "特征与原型相似度",
    "confidence_bins": "置信度分箱",
    "confident_destinations": "高置信漏分去向",
    "confident_scans": "高置信错误最多的帧",
    "sequence": "序列",
    "missing_scans": "排除帧数",
    "valid_scans": "有效扫描数",
    "predicted_points": "预测点数",
    "valid_classes": "有效类别数",
    "destination": "预测为",
    "share": "占真值 (%)",
    "error_share": "占漏分 (%)",
    "source_class": "真值类别",
    "fp_share": "占误检 (%)",
    "missed_frames": "完全漏分帧次",
    "miss_rate": "完全漏分率 (%)",
    "mean_recall": "平均实例召回 (%)",
    "main_wrong": "主要漏分去向",
    "main_count": "该去向点数",
    "instance_scans": "实例帧次",
    "hit_switches": "命中状态切换次数",
    "hit_switch_rate": "命中状态切换率 (%)",
    "rank": "排名",
    "first_points": "首帧真值点数",
    "worst_recall": "最低召回 (%)",
    "first_distance": "首帧距离 (m)",
    "distance_m": "中心距离 (m)",
    "low": "召回阈值 (%)",
    "min_distance": "最小距离 (m)",
    "unique": "每个实例保留一段",
    "rank_by": "排序指标",
    "limit": "最多返回",
    "returned": "返回片段数",
    "focus": "定位扫描号",
    "replay_start": "回放起始",
    "replay_stop": "回放结束",
    "highlighted": "片段内高亮点数",
    "probe_id": "推理指纹",
    "confidence_cutoff": "高置信阈值",
    "misses": "漏分点数",
    "confident_share": "占漏分 (%)",
    "archive_agreement": "与归档一致率 (%)",
    "same_misses": "与归档均漏分",
    "group": "分组",
    "centroid_norm": "类内紧凑度",
    "mean_confidence": "平均最大概率",
    "true_prob": "平均行人概率",
    "global_sim": "全局行人相似度",
    "person_sim": "距离原型相似度",
    "bg_sim": "最相似背景",
    "margin": "对最强异类余量",
    "predicted_sim": "预测类相似度",
    "unknown_id": "未分配实例 ID 的点",
}
# Avoid reusing temporal comparison labels for hit/no-hit switches.
KEYS = {
    "observations": "instance_scans",
    "flips": "hit_switches",
    "flip_percent": "hit_switch_rate",
    "distance": "distance_m",
}
NOTES = {
    "zh": "仅用选定模型和真值。指标以 % 计，空值为无有效分母。点级距离采用三维距离，实例按水平中位中心分组，均左闭右开。ID 0 不参与实例统计。完全漏分指一个实例在一帧内命中 0 点。闪烁要求连续片段内至少两次有命中与零命中切换。边界指 0.2 m 内有其他有效真值类别的点。",
    "en": "Selected checkpoint against truth. Scores in %, blanks undefined. 3D point range and horizontal median instance range use half-open bins. ID 0 excluded from instance statistics. A complete miss has zero hits. Flicker requires at least two changes between hit and no hit. Boundary means a different valid GT class within 0.2 m.",
}
EXTRA = {
    "zh": "独立单视图只统计真值行人点，置信度与类别概率为 0–1。相似度为余弦值，余量为行人相似度减最强异类相似度，紧凑度是单位特征均值的模。与归档分开解读，相关性不能证明原因。",
    "en": "The separate single-view probe uses true person points. Probabilities in 0–1. Cosine margin is person minus best other class. Compactness is the norm of mean unit features. Do not pool with archive metrics or infer causality.",
}


def sections(data):
    return [
        dict(
            name=name,
            scope=dict(data["scope"]),
            rows=[{KEYS.get(key, key): v for key, v in r.items()} for r in rows],
        )
        for name, rows in data["parts"].items()
    ]


def note(tables, lang, paired):
    solo = any("model" in t["scope"] for t in tables)
    result = (
        [paired] if not solo or any("model" not in t["scope"] for t in tables) else []
    )
    if solo:
        result.append(NOTES[lang])
    if any(t["scope"].get("probe_id") for t in tables):
        result.append(EXTRA[lang])
    return " ".join(result)


def plot(t, lang, fmt):
    rows = t["rows"]
    zh = lang == "zh"
    if not rows:
        return ""
    if t["name"] == "single_overview":
        return (
            '<div class="metrics">'
            + "".join(
                f"<div>{label}<b>{escape(fmt(rows[0][key]))}{unit if rows[0][key] is not None else ''}</b></div>"
                for key, label, unit in [
                    ("miou", "mIoU", "%"),
                    ("accuracy", "点准确率" if zh else "Point accuracy", "%"),
                    ("points", "有效点" if zh else "Valid points", ""),
                    ("valid_classes", "有效类别" if zh else "Valid classes", ""),
                ]
            )
            + "</div>"
        )
    if t["name"] == "person_gates" and all(r["residual_weight"] == 0 for r in rows):
        return (
            "<p>这份权重的行人距离残差系数均为 0，重建的行人距离原型与全局原型一致。原型用于训练监督，推理通过分类头输出。仅凭该快照无法归因。</p>"
            if zh
            else "<p>All person residual weights are zero. Reconstructed person prototypes equal the global prototype. The classifier makes predictions. This snapshot alone cannot establish causation.</p>"
        )
    if t["name"] != "single_joint":
        return ""
    bands = list(dict.fromkeys(r["band"] for r in rows))
    sizes = list(dict.fromkeys(r["points_per_instance"] for r in rows))
    cells = {(r["band"], r["points_per_instance"]): r for r in rows}
    hint = (
        "颜色越深，完全漏分率越高。每格列出完全漏分帧次 / 实例帧次和漏分点最多的去向。* 表示不足 30 次观测。"
        if zh
        else "Darker cells indicate more complete misses. Counts show missed / observed instance scans and the most common wrong class. * Fewer than 30 observations."
    )
    label = "距离 / 真值点数" if zh else "Range / GT points"
    out = [
        f'<p>{hint}</p><div class="scroll" tabindex="0"><table class="joint"><thead><tr><th>{label}</th>'
    ]
    out.extend(f"<th>{escape(size)}</th>" for size in sizes)
    out.append("</tr></thead><tbody>")
    for band in bands:
        out.append(f"<tr><td>{escape(band)} m</td>")
        for size in sizes:
            r = cells[band, size]
            value = r["miss_rate"]
            if value is None:
                out.append("<td>—</td>")
                continue
            tone = round(value * 0.32)
            star = "*" if r["instance_scans"] < 30 else ""
            out.append(
                f'<td style="--tone:{tone}%"><strong>{value:.1f}%{star}</strong>'
                f"<span>{r['missed_frames']} / {r['instance_scans']}</span>"
                f"<span>{escape(r['main_wrong'] or '—')}</span></td>"
            )
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)
