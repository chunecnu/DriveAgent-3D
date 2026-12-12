"""Resume a verified one-checkpoint finding in the existing SemanticKITTI player."""

from uuid import uuid4

from .single_index import NAMES, SEQUENCE, digest

PENDING = "sk_pending_single"
CURRENT = "sk_single_replay"


def plan(s, category, instance, first, last, focus, context=0, destination=None):
    if not 0 <= context <= 10 or not s.lo <= first <= focus <= last <= s.hi:
        raise ValueError("Choose a valid focus and 0–10 context scans.")
    if destination == category:
        raise ValueError("A wrong destination must differ from the true class.")
    lo, hi = max(s.lo, first - context), min(s.hi, last + context)
    if hi - lo + 1 > 1000:
        raise ValueError("Pick a shorter interval (up to 1000 scans).")
    sigs = dict(
        s.db.execute(
            "SELECT n,signature FROM scans WHERE n BETWEEN ? AND ? AND status='ok'",
            (lo, hi),
        )
    )
    if len(sigs) != hi - lo + 1:
        raise ValueError("Missing replay scans in this interval. Reduce the context.")
    return dict(
        sequence=SEQUENCE,
        model=s.model,
        revision=s.meta["revision"],
        category=category,
        instance=instance,
        first=first,
        last=last,
        focus=focus,
        start=lo,
        stop=hi,
        destination=destination,
        signatures=sigs,
        token=uuid4().hex,
    )


def apply(state, sequence, frames):
    pending = state.pop(PENDING, None)
    if not pending:
        return
    start = pending["start"]
    count = pending["stop"] - start + 1
    if sequence != pending["sequence"] or start not in frames:
        raise ValueError("Missing replay sequence or scan.")
    pos = frames.index(start)
    if frames[pos : pos + count] != list(range(start, start + count)):
        raise ValueError("Replay scans changed. Check the data.")
    for key in (
        "sk_review",
        "sk_instance",
        "sk_nearest",
        "sk_pending_classes",
        "sk_pending_errors",
        "sk_pending_instance",
        "sk_pending_nearest",
        "sk_pending_review",
    ):
        state.pop(key, None)
    maximum = min(1000, len(frames) - pos)
    state.update(
        {
            CURRENT: pending,
            "sk_view": "连续多帧" if count > 1 else "单帧",
            "sk_start_" + sequence: start,
            f"sk_window_length_{sequence}_{maximum}": count,
            "sk_inference_mode": "标注与已有预测",
            "sk_source_" + sequence: pending["model"],
            "sk_classes": [],
            "sk_highlight_mode": "semantic",
            "sk_error_frame": None,
        }
    )


def mask(active, n, points, truth, instances, values):
    if (
        truth is None
        or instances is None
        or values is None
        or (
            digest(points[:, :3], truth, instances, values)
            != active["signatures"].get(n)
        )
    ):
        raise ValueError("案例快照与当前数据不一致，请重新分析。")
    hits = (truth == NAMES.index(active["category"])) & (values != truth)
    if active["instance"] is not None:
        hits &= instances == int(active["instance"])
    if active["destination"]:
        hits &= values == NAMES.index(active["destination"])
    return hits
