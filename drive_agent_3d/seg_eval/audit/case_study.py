"""Local evidence for a specific highlighted error. Never derives a cause from a class score."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..evidence import boundary_mask
from .diagnosis import label

# Ground truth and prediction use the same three inks. Proximity is a separate encoding.
INKS = ("#59dfc2", "#ffbb64", "#baa1ff", "#ffcf50", "#ff745c")
PLANAR = {
    "terrain",
    "other-ground",
    "road",
    "driveable_surface",
    "other_flat",
    "parking",
    "sidewalk",
    "walkable",
    "curb",
    "lane-marker",
}
PERSON = {"person", "pedestrian", "bicyclist", "motorcyclist"}
RIDE = {"bicycle", "motorcycle", "bicyclist", "motorcyclist"}
RADIUS = 2.0
CONTACT = 0.20


@dataclass(frozen=True)
class Sample:
    errors: int
    support: int

    @property
    def rate(self):
        return 100 * self.errors / self.support if self.support else None


@dataclass(frozen=True)
class Patch:
    src: int
    dst: int
    other: int | None
    center: tuple[float, float]
    extent: int
    near: Sample
    away: Sample
    outside: Sample
    opposite: Sample
    low: Sample
    high: Sample
    lower_mode: int | None
    upper_mode: int | None
    local_hits: int
    height_gap: tuple[float, float] | None
    flattened_gap: float | None
    background: tuple[int, int] | None
    images: tuple[str, ...]

    @property
    def local(self):
        return Sample(
            self.near.errors + self.away.errors, self.near.support + self.away.support
        )


def _views(
    xyz, truth, pred, src, dst, other, eligible, pair, contact, plan, center, height_gap
):
    """Three equal-scale orthographic projections. Context cannot obscure a highlighted point."""
    from .plates import BG

    w, h = 768, 456
    if plan:
        uv = np.column_stack((-xyz[:, 1], -xyz[:, 0]))
    else:
        # Horizontal axis tangential to the line of sight. Vertical axis is ego Z.
        x, y = center
        axis = np.array([y, -x]) / np.hypot(x, y) if x or y else np.array([1.0, 0.0])
        uv = np.column_stack((xyz[:, :2] @ axis, -xyz[:, 2]))
    region = uv[eligible]
    origin = (region.min(0) + region.max(0)) / 2
    sx, sy = np.maximum(np.ptp(region, axis=0), [2.2, 1.45])
    scale = min((w - 72) / sx, (h - 92) / sy)
    u, v = np.rint((uv - origin) * scale + [w / 2, h / 2 - 16]).astype(int).T
    visible = (u > 8) & (v > 8) & (u < w - 8) & (v < h - 8)
    images = []
    for labels in (truth, pred, None):
        canvas = np.full((h, w, 3), BG, dtype=np.uint8)

        def dots(mask, ink, r, *, canvas=canvas):
            x, y = u[visible & mask], v[visible & mask]
            rgb = list(bytes.fromhex(ink[1:]))
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if dx * dx + dy * dy <= r * r + 1:
                        canvas[y + dy, x + dx] = rgb

        dots(visible, "#52697a", 1)
        radius = 2 if eligible.sum() >= 900 else 4 if eligible.sum() >= 120 else 6
        if labels is None:
            dots(pair & contact, INKS[3], radius)
            dots(pair & ~contact, INKS[4], radius)
        else:
            # Only valid context is colored. Force the case layer above contextual labels.
            for mask in ((truth >= 0) & ~eligible, eligible & ~pair, pair):
                for idx, key in enumerate((src, dst, other)):
                    if key is not None:
                        dots(
                            mask & (labels == key),
                            INKS[idx],
                            radius if (mask & eligible).any() else 2,
                        )
        image = Image.fromarray(canvas)
        draw = ImageDraw.Draw(image)
        length = min((0.2, 0.5, 1, 2, 5, 10, 20), key=lambda x: abs(x * scale - 96))
        width = round(length * scale)
        draw.rectangle((14, h - 46, 104 + width, h - 7), fill=BG)
        draw.line(
            (26, h - 30, 26, h - 22, 26 + width, h - 22, 26 + width, h - 30),
            fill="white",
            width=2,
        )
        draw.text(
            (37 + width, h - 39),
            f"{length:g} m",
            fill="white",
            font=ImageFont.load_default(size=25),
        )
        if height_gap is not None and labels is truth and not plan:
            # A gap in elevation between observed returns is not proof of occlusion.
            bottom, top = height_gap
            y1, y2 = [
                round((-z - origin[1]) * scale + h / 2 - 16) for z in (top, bottom)
            ]
            for y in (y1, y2):
                for x in range(22, w - 34, 15):
                    draw.line((x, y, x + 6, y), fill="#bbd7e5", width=2)
                draw.line((w - 36, y, w - 15, y), fill="white", width=2)
            draw.line((w - 24, y1, w - 24, y2), fill="white", width=2)
            draw.text(
                (w - 42, (y1 + y2) / 2),
                f"{top - bottom:.2f} m",
                anchor="rm",
                fill="white",
                stroke_width=3,
                stroke_fill=BG,
                font=ImageFont.load_default(size=25),
            )
        with io.BytesIO() as buf:
            image.save(buf, "PNG", compress_level=3)
            images.append(
                "data:image/png;base64,"
                + base64.b64encode(buf.getvalue()).decode("ascii")
            )
    return tuple(images)


def _height_gap(pts, wrong):
    """Remove a single local trend from true surface returns, never from their labels."""
    if len(pts) < 60:
        return None
    xy = pts[:, :2].astype(float)
    xy -= xy.mean(0)
    z = pts[:, 2] - pts[:, 2].astype(float).mean()
    slopes, _, rank, span = np.linalg.lstsq(xy, z, rcond=None)
    if rank < 2 or span[-1] / np.sqrt(len(pts)) < 0.08:
        return None  # no stable plane from a single scan line
    # A least-squares round-off must not split a flat row of LiDAR returns.
    residual = np.round(z - xy @ slopes, 7)
    upper = residual > np.median(residual)
    if min(upper.sum(), (~upper).sum()) < 20 or np.ptp(residual) < 1e-5:
        return None
    return float((wrong[upper].mean() - wrong[~upper].mean()) * 100)


def _behind(query, background):
    """Plan-view evidence only, relative to the ego origin. No visibility/occlusion claim."""
    if not len(query) or not len(background):
        return 0
    theta = np.arctan2(background[:, 1], background[:, 0])
    order = np.argsort(theta)
    angles = theta[order].astype(float)
    angles = np.concatenate((angles - 2 * np.pi, angles, angles + 2 * np.pi))
    ranges = np.tile(np.linalg.norm(background[order, :2], axis=1), 3)
    center = np.arctan2(query[:, 1], query[:, 0]).astype(float)
    left = np.searchsorted(angles, center - np.deg2rad(0.5))
    right = np.searchsorted(angles, center + np.deg2rad(0.5), side="right")
    # Only compare with points along the same bearing, not a full N x N matrix.
    n = 0
    for lo, hi, distance in zip(left, right, np.linalg.norm(query[:, :2], axis=1)):
        delta = ranges[lo:hi] - distance
        if np.any((delta > 0.5) & (delta <= 15)):
            n += 1
    return n


def measure(xyz, truth, pred, error, area, names, *, draw=False, isolated=False):
    """Sample one occupied patch, not the centroid of disconnected failures.

    The query refers to a *direction*, even for FPs. All rates use eligible GT
    source points as denominator. For comparison the outside group is scan-wide.
    """
    k = len(names)
    codes = truth[error].astype(np.int64) * k + pred[error]
    if (
        not len(codes)
        or np.any(truth[error] < 0)
        or not np.all(area[error])
        or np.any(pred[error] == truth[error])
    ):
        raise ValueError("Expected nonempty scored errors")
    src, dst = divmod(int(np.bincount(codes).argmax()), k)
    direction = error & (truth == src) & (pred == dst)
    xy = xyz[direction, :2]
    grid = np.floor(xy)
    cells, counts = np.unique(grid, axis=0, return_counts=True)
    best = cells[counts.argmax()]
    candidates = xy[(grid == best).all(axis=1)]
    center = candidates[
        np.argmin(np.sum((candidates - (best + 0.5)) ** 2, axis=1))
    ].astype(float)
    r2 = np.sum((xyz[:, :2] - center) ** 2, axis=1)
    window = r2 <= RADIUS**2
    eligible = window & area & (truth == src)
    local = eligible & direction
    # Search the extra rim too. A GT neighbor just outside the crop still counts.
    rim = r2 <= (RADIUS + CONTACT) ** 2
    pair_gt = np.where(eligible[rim], 0, np.where(truth[rim] == dst, 1, -1))
    contact = np.zeros(len(xyz), bool)
    contact[rim] = boundary_mask(xyz[rim], pair_gt, 0, CONTACT)
    above = xyz[:, 2] > np.median(xyz[eligible, 2])
    second = pred[eligible & ~direction & (pred != src)]
    other = int(np.bincount(second.astype(int)).argmax()) if len(second) else None

    def mode(mask):
        counts = np.bincount(pred[mask].astype(int), minlength=k)
        # A tied vote is not a distinct leading prediction.
        return (
            int(counts.argmax())
            if (counts == counts.max()).sum() == 1 and counts.max()
            else None
        )

    def sample(mask, cls=dst):
        return Sample(int((mask & (pred == cls)).sum()), int(mask.sum()))

    height_gap = None
    if isolated and names[src] not in PLANAR and eligible.sum() >= 20:
        z = np.sort(xyz[eligible, 2].astype(float))
        tail = max(3, len(z) // 10)
        # Require support on both sides so an isolated outlier is not called a gap.
        lower = int(np.argmax(np.diff(z[tail - 1 : len(z) - tail + 1]))) + tail - 1
        if z[lower + 1] - z[lower] >= max(0.35, 0.25 * np.ptp(z)):
            height_gap = (z[lower], z[lower + 1])
    gap = (
        _height_gap(xyz[eligible], direction[eligible])
        if names[src] in PLANAR
        else None
    )
    background = None
    if names[src] in PERSON and names[dst] in {
        "building",
        "manmade",
        "vegetation",
        "fence",
        "wall",
    }:
        target = xyz[truth == dst]
        background = (
            _behind(xyz[local], target),
            _behind(xyz[eligible & (pred == src)], target),
        )
    images = ()
    if draw:
        images = _views(
            xyz[window],
            truth[window],
            pred[window],
            src,
            dst,
            other,
            eligible[window],
            local[window],
            contact[window],
            names[src] in PLANAR,
            center,
            height_gap,
        )
    return Patch(
        src,
        dst,
        other,
        tuple(center),
        int(direction.sum()),
        sample(eligible & contact),
        sample(eligible & ~contact),
        sample(~window & (truth == src)),
        sample(window & (truth == dst), src),
        sample(eligible & ~above),
        sample(eligible & above),
        mode(eligible & ~above),
        mode(eligible & above),
        int((eligible & (pred == src)).sum()),
        height_gap,
        gap,
        background,
        images,
    )


def _history(case, strip, names, en):
    """Read the displayed scans only. Do not turn class counts into object tracks."""

    def t(zh, english):
        return english if en else zh

    seen = [s for s in strip if s["denom"]]
    if len(seen) < 2:
        return ""
    if case["kind"] == "object":
        majority = [s for s in seen if s.get("leader") is not None]
        if majority:
            a = majority[0]
            b = next((s for s in majority[1:] if s["leader"] != a["leader"]), None)
            if b:
                x, y = [label(names[v["leader"]], en) for v in (a, b)]
                return t(
                    f"第 {a['n']} 帧超过一半的点被判为{x}，到第 {b['n']} 帧则以{y}为主。复查时要分开看这两帧。",
                    f"The majority label changes from {x} in scan {a['n']} to {y} in {b['n']}. Check both before attributing the whole interval to one cause.",
                )
        if all(s["bad"] == s["denom"] for s in seen):
            return t(
                "所示各帧均全漏。回看前后首次恢复的位置，检查点数增加后能否重新识别。",
                "All illustrated observations are misses. Check the first recovery on either side for a change in point count.",
            )
        return t(
            "对齐命中与漏分帧，检查同一目标的可见轮廓是否发生变化。",
            "Compare the visible outline in scans with and without hits.",
        )
    if case["kind"] in ("pair", "fp"):
        start, end = seen[0]["n"], seen[-1]["n"]
        if all(s["bad"] > 0 for s in seen):
            return t(
                f"第 {start}–{end} 帧中所示各帧都有这类错误。先按位姿对齐，再检查错点是否落在同一处。类别统计无法确认是同一目标。",
                f"The error recurs in the scans shown from {start} to {end}. Register them by pose before testing for spatial overlap. Class totals cannot establish identity.",
            )
        return t(
            "相邻帧中存在有样本却没有该错误的帧，可用作对照。先核实两帧是否覆盖同一片区域。",
            "A nearby scan has support but no such errors. Check field-of-view overlap before using it as a control.",
        )
    return ""


def _interpret(p, kind, names, en):
    """Choose a hypothesis only after examining the observed pair and its spatial support."""

    def t(zh, english):
        return english if en else zh

    src, dst = names[p.src], names[p.dst]
    a, b = label(src, en), label(dst, en)
    limited = p.local.support < 20 or p.local.errors < 5
    different_modes = (
        min(p.high.support, p.low.support) >= 10
        and None not in (p.lower_mode, p.upper_mode)
        and p.upper_mode != p.lower_mode
    )
    # Selection already imposes GT boundary proximity on edge/interior cases.
    # Never use those masks alone as evidence of a boundary effect.
    contrast = (
        kind not in ("edge", "interior")
        and min(p.near.support, p.away.support) >= 20
        and p.near.rate >= p.away.rate + 20
        and p.near.errors * 2 >= p.local.errors
    )
    if limited:
        return (
            t(
                "局部样本有限，先确认目标轮廓",
                "Too little local support to resolve the shape",
            ),
            t(
                f"只有少量点支持{a}被判成{b}这一方向，个别点的标注变化就可能改变判断。当前证据不足以归因。",
                f"Too few points support {a} → {b}. Individual label changes can alter the finding. The cause is unresolved.",
            ),
            t(
                "先查原始点序和标注，再找同距离、同类别且点数更多的帧。若轮廓变完整后仍错向同一类，单靠点少就解释不了。",
                "Check point order and labels, then find denser scans at matched range. If the same confusion persists on a complete outline, sparsity alone cannot explain it.",
            ),
        )
    if contrast:
        return (
            t(
                "靠近两类交界的点更容易分错",
                "Errors concentrate near the class interface",
            ),
            t(
                f"同一窗口里，紧邻{b}真值的{a}点更容易被划进{b}。需区分预测边沿外扩和标注分界不一致。",
                f"True {a} points next to {b} are more often absorbed into {b}. A shifted prediction and inconsistent annotations can look alike.",
            ),
            t(
                "沿交界做垂直剖面，依次去掉 10、20、40 cm 邻域再算误分率。若剩余区域仍大面积出错，应转查整片类别混淆。",
                "Cut across the interface. Recompute error rates after excluding 10, 20 and 40 cm bands. If errors persist across the remaining region, inspect class confusion beyond the edge.",
            ),
        )
    if p.height_gap:
        bottom, top = p.height_gap
        return (
            t(
                f"真值回波中间有 {top - bottom:.2f} m 的高度空档",
                f"A {top - bottom:.2f} m gap separates the returns",
            ),
            t(
                f"这个高度区间内没有该实例的{a}标注点。上下两段回波可能缺少连接轮廓。扫描线间隔、遮挡和标签缺口都可能造成这种现象。",
                f"No labeled {a} returns lie in this interval. Scan spacing, occlusion or a labeling gap could each break the outline.",
            ),
            t(
                f"查看空档处的原始点和可用相机图像。有回波却未标成{a}，先查标签。若无回波，找相邻帧中空档缩小的时刻。若仍错判为{b}，轮廓缺失解释不足。",
                f"Inspect raw points and available images in the gap. Audit other labels there. If empty, find a scan where the gap closes. Continued confusion with {b} weakens the missing-outline hypothesis.",
            ),
        )
    if src in RIDE and dst in PERSON | RIDE:
        if (
            different_modes
            and {names[p.lower_mode], names[p.upper_mode]} & RIDE
            and {names[p.lower_mode], names[p.upper_mode]} & {"person", "pedestrian"}
        ):
            return (
                t(
                    "同一目标的高低两部分被分成不同类别"
                    if kind == "object"
                    else "高低两部分被分成不同类别",
                    "The upper and lower returns have different labels",
                ),
                t(
                    "预测把人的轮廓和车体分开了。一个可能的原因是接触处回波不连贯，也要核对骑乘状态下人和车的标注范围。",
                    "The prediction separates human and vehicle shapes. A gap at the contact area could explain the split. Check which returns the riding label covers.",
                ),
                t(
                    "侧看人车接触处，找轮廓连续和断开的帧各一组，匹配距离与点数。若接触清楚时仍上下分错，优先复核骑乘类别的标注规则。",
                    "Compare continuous and broken contact outlines at matched range and point count. If the split persists with clear contact, review the riding-label convention.",
                ),
            )
        return (
            t(
                f"{a}轮廓主要被判为{b}"
                if p.local.errors * 2 > p.local.support
                else f"{a}局部与{b}混淆",
                f"{a.capitalize()} returns confused with {b}",
            ),
            t(
                f"局部轮廓可能只保留了类似{b}的部分。先检查车轮、车架与人形回波能否分开，再考虑类别定义差异。",
                f"The visible outline may resemble {b}. Inspect wheels, frame and human returns separately before attributing the confusion to class definitions.",
            ),
            t(
                "对照轮廓完整和只见局部的帧，核对标注框与实际回波。若车轮清晰时也同样分错，局部遮挡不足以解释，应复查人车标签归属。",
                "Compare complete and partial outlines against their labels. If visible wheels do not reduce confusion, check which points belong to vehicle and rider.",
            ),
        )
    if p.flattened_gap is not None and min(p.high.support, p.low.support) >= 20:
        raw = p.high.rate - p.low.rate
        residual = p.flattened_gap
        if abs(raw) >= 20 and abs(residual) < abs(raw) / 2:
            return (
                t(
                    "扣除局部坡度后，高低两组差异缩小",
                    "The height gap shrinks after slope adjustment",
                ),
                t(
                    f"扣除局部坡度后，高低两组的误分率差从 {raw:+.1f} 变为 {residual:+.1f} 个百分点。原先的差异可能与坡面位置有关。",
                    f"The upper-minus-lower gap falls from {raw:+.1f} to {residual:+.1f} pp after detrending. Height may be standing in for position on a slope.",
                ),
                t(
                    f"已用窗口内{a}真值点拟合平面，按残差中位数重新分组。再抽取同距离的平地和坡地复算。若差异仅在坡地出现，优先查坡面分界。",
                    f"Refit a plane to local {a} labels and split by median residual as done here. Repeat on flat and sloping controls at matched range. A slope-only gap warrants boundary review.",
                ),
            )
    if src in PLANAR and dst in PLANAR:
        return (
            t(
                "两类地表在局部成片混淆"
                if p.local.rate >= 70
                else "地表类别在局部混淆",
                "Look for a missing surface transition",
            ),
            t(
                f"{a}和{b}可能在这里呈现相似的平面。需要分清现场是否有路缘或坡度变化，以及真值是否按道路用途划分。",
                f"{a.capitalize()} and {b} may share a flat profile. Check for a curb or slope break and whether labels reflect road use rather than geometry.",
            ),
            t(
                "沿地面横切，分别抽查有台阶与平滑过渡的路段。若有清楚高差仍整片错，按场景复核两类标注口径和类别映射。",
                "Compare cross sections with and without a height step. If the wrong class spans even clear steps, audit annotation conventions and class mappings by scene.",
            ),
        )
    if src in PLANAR and dst in {"vegetation", "tree-trunk", "trunk"}:
        return (
            t("地表被划入植被区域", "Surface returns assigned to vegetation"),
            t(
                "地面起伏和贴地植被可能产生相近的高度分布。高度分组还可能受坡度影响，不能直接当作草木高度。",
                "Uneven terrain can resemble low vegetation. The height split may also reflect a slope and does not establish vegetation height.",
            ),
            t(
                "先拟合局部地面，按离地高度复算误分。若扣除坡度后差异消失，优先查地形。若仍集中在凸起处，再用相邻帧核对植被覆盖。",
                "Fit a ground plane and re-bin by height above it. A vanishing gap points to slope. If raised points still dominate, check vegetation cover in nearby scans.",
            ),
        )
    if p.background is not None and p.local.errors >= 20:
        behind, hits = p.background
        if behind * 2 < p.local.errors:
            return (
                t(
                    "多数错点后方未观测到同方位背景",
                    "Most errors lack matching returns behind them",
                ),
                t(
                    f"若是{b}背景干扰，错点后方应常有{b}回波。实际仅 {behind}/{p.local.errors} 个错点符合。仅凭投影重叠难以解释其余错误。",
                    f"A background explanation predicts {b} returns behind the errors. Only {behind}/{p.local.errors} meet that test. Overlap alone poorly explains the remainder.",
                ),
                t(
                    f"从自车中心看，统计方位差 ≤0.5°、远 0.5–15 m 的{b}真值。再查原始视角和相邻帧。若背景分离后仍错，检查{a}轮廓是否被截断。",
                    f"Screen for true {b} within 0.5° of ego bearing and 0.5–15 m farther out. Check other views. Persistent errors without overlap warrant checking incomplete outlines.",
                ),
            )
        if p.local_hits >= 20 and behind / p.local.errors > hits / p.local_hits + 0.2:
            return (
                t(
                    "错点比命中点更常与背景同向",
                    "More background alignment for errors than hits",
                ),
                t(
                    f"同方位有{b}背景的错点有 {behind}/{p.local.errors}，命中点有 {hits}/{p.local_hits}。背景干扰值得复查，但同方位不能证明遮挡。",
                    f"Aligned {b} returns occur behind {behind}/{p.local.errors} errors versus {hits}/{p.local_hits} hits. Bearing overlap cannot establish occlusion.",
                ),
                t(
                    "以自车为原点，按方位差 ≤0.5°、远 0.5–15 m 筛查。再控制距离和点数，比较背景分离前后。若差异消失，优先查采样密度。",
                    "Use ego bearings within 0.5° and 0.5–15 m farther range. Compare with separated backgrounds at matched range and point count. A vanishing gap warrants density checks.",
                ),
            )
    if src in PERSON and dst not in PERSON | RIDE:
        return (
            t(f"{a}回波被归入{b}", "Check foreground and background separation"),
            t(
                f"{a}与{b}在观察方向上可能重叠。点云投影中看似连在一起的部分，实际深度可能不同，仅看俯视图无法认定遮挡。",
                f"{a.capitalize()} and {b} may overlap in the viewing direction despite a depth gap. A projection alone cannot establish occlusion.",
            ),
            t(
                f"从雷达原点沿视线检查深度分层，再选同距离、点数相近且背后没有{b}的{a}作对照。若仍频繁错分，背景重叠的解释就较弱。",
                f"Inspect depth layers along the sensor ray. Match range and point count to {a} without {b} behind them. Persistent errors there weaken the overlap hypothesis.",
            ),
        )
    vehicles = {
        "car",
        "truck",
        "trailer",
        "bus",
        "construction_vehicle",
        "other-vehicle",
    }
    if src in vehicles and dst in vehicles:
        return (
            t("检查车身是否只露出局部", "Check how much of the vehicle is visible"),
            t(
                f"若回波只覆盖车身一侧，{a}和{b}可能都呈现相近的平面。车型标注口径也会影响判断。",
                f"A partial side view can make {a} and {b} look alike. The taxonomy may also split similar vehicles.",
            ),
            t(
                f"沿车身长轴复看车头、车尾和车顶。选择整车可见与只见侧面的帧作对照。整车可见仍错时，核对{b}的标注定义及反向误报。",
                f"Check the roof and both ends. Match full views with side-only views. If full vehicles still fail, check {b} definitions and reverse errors.",
            ),
        )
    if dst in PERSON | RIDE and src not in PERSON | RIDE:
        return (
            t(
                f"局部{a}被误认作{b}",
                "Check whether a partial outline mimics the target",
            ),
            t(
                f"部分{a}回波可能在单一视角下呈现类似{b}的轮廓，或这一处的真值缺少目标。",
                f"Part of the {a} outline may resemble {b} from this angle. A missing label is also possible.",
            ),
            t(
                f"将前后帧按位姿对齐，核对错点是否固定在{a}表面。若能看到独立的{b}轮廓，先复核标注。否则按相似外形归档误报。",
                f"Register neighboring scans. Check if returns stay attached to {a}. A distinct {b} outline calls for label review. Otherwise group similar false positives.",
            ),
        )
    if p.near.errors == 0:
        why = t(
            f"这处{a}与{b}错分没有紧邻的{b}标注支撑。局部可见形状相似可能比简单的边界偏移更值得排查。",
            f"No true {b} points adjoin these errors. Test outline similarity before attributing them to an edge shift.",
        )
    elif p.opposite.errors:
        why = t(
            f"窗口内也有{p.opposite.errors:,}点从{b}错分为{a}。边界两侧都存在错点，可能是局部标签混杂。",
            f"The reverse direction occurs on {p.opposite.errors:,} points in the patch. Inspect mixed labels on both sides.",
        )
    else:
        why = t(
            f"有{a}错点与{b}真值相邻，先检查局部是否把两种轮廓当成了一个整体。",
            f"Some {a} errors touch true {b} returns. Check whether adjacent outlines were merged.",
        )
    return (
        t(f"先核对{a}的局部轮廓", f"Inspect {a} and {b} in the same patch"),
        why,
        t(
            f"按相近距离与点数，分别选紧邻和远离{b}的{a}作对照。若远离时仍错，检查完整轮廓与标签映射。若只在接触处错，复核分界。",
            f"Match {a} by range and size with and without adjacent {b}. Persistent errors away from contact warrant outline and label checks. Otherwise inspect the boundary.",
        ),
    )


def read_patch(p, names, case, strip=(), *, en=False):
    """Observations from measured returns are distinct from proposed explanations and tests."""

    def t(zh, english):
        return english if en else zh

    def cat(k):
        return label(names[k], en)

    a, b = cat(p.src), cat(p.dst)
    x, y = p.center
    where = t(
        f"自车{'前' if x >= 0 else '后'}方 {abs(x):.1f} m、{'左' if y >= 0 else '右'}侧 {abs(y):.1f} m",
        f"{abs(x):.1f} m {'ahead' if x >= 0 else 'behind'}, {abs(y):.1f} m {'left' if y >= 0 else 'right'}",
    )
    title, why, check = _interpret(p, case["kind"], names, en)
    if p.local.support < 20 or p.local.errors < 5:
        observation = t(
            f"图中{a}有 {p.local.errors} 个点被判成{b}。只能确认这批点的错误方向。",
            f"{p.local.errors} true {a} points were labeled {b}. Only this local error direction is established.",
        )
    elif (
        min(p.high.support, p.low.support) >= 10
        and None not in (p.lower_mode, p.upper_mode)
        and p.lower_mode != p.upper_mode
    ):
        hi, lo = cat(p.upper_mode), cat(p.lower_mode)
        observation = t(
            f"按{a}点的高度中位数分两组，高处最常判为{hi}，低处最常判为{lo}。",
            f"Split true {a} returns at median height. The leading prediction is {hi} above the median and {lo} below or at it.",
        )
    elif p.local.errors == p.local.support:
        observation = t(
            f"窗口内的{a}点全被判成{b}。检查时要覆盖整个高亮区域。",
            f"Every eligible {a} point in the window takes the {b} label. None retains the original class.",
        )
    elif p.local_hits == 0:
        observation = t(
            f"窗口内没有命中{a}。其中有 {p.local.errors:,} 点被判成{b}，其余流向别的类别。",
            f"No eligible {a} point is correct. {p.local.errors:,} became {b}, with the rest assigned to other classes.",
        )
    elif p.outside.support >= 20 and p.local.rate > p.outside.rate + 20:
        observation = t(
            f"这个窗口内的{a}被判成{b}的比例高于同帧窗口外。可把窗外的同类点作为对照，检查两处的轮廓差异。",
            f"Confusion with {b} is stronger in this patch. Compare the visible outline with other {a} returns outside it in the same scan.",
        )
    else:
        observation = t(
            f"同一窗口里，部分{a}被判为{b}，也保留了正确的{a}点。优先检查两批点之间的过渡位置。",
            f"True {a} points include both hits and predictions of {b}. Inspect where the labels change.",
        )
    if case["kind"] in ("edge", "interior"):
        caution = t(
            "本例按边界条件预选，不能用它推断全帧的边界效应。",
            "The boundary filter prevents a scan-wide boundary inference.",
        )
    elif not p.opposite.support and not p.near.errors:
        caution = t(
            f"窗口里没有{b}真值，无法用窗口内两类交界来解释。",
            f"The patch has no true {b} returns to form a local interface.",
        )
    elif not p.near.errors:
        caution = t(
            f"这些错点周围 20 cm 内均无{b}真值，单看两类接缝会漏掉问题。",
            f"No such errors lie within 20 cm of a true {b} point. Checking the seam alone would miss them.",
        )
    elif not p.away.errors:
        caution = t(
            f"该方向错点全部紧邻{b}真值，先复核接缝。",
            f"All such errors adjoin {b} labels. Check the seam first.",
        )
    else:
        caution = t(
            f"排除紧邻{b}真值的点后，还有 {p.away.errors:,} 个错点需要解释。",
            f"Excluding points adjacent to {b} still leaves {p.away.errors:,} errors.",
        )
    history = _history(case, strip, names, en)
    return dict(
        title=title,
        src=a,
        dst=b,
        other=cat(p.other) if p.other is not None else None,
        where=where,
        plan=names[p.src] in PLANAR,
        observation=observation,
        caution=caution,
        hypothesis=why,
        check=check,
        history=history,
        inks=INKS,
    )
