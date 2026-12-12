"""Compare frozen masks, reading a candidate scan once for all matching regions."""

from collections import defaultdict
from zipfile import BadZipFile
import json
import numpy as np
from . import review
from .catalog import opened
from ..study import require_access


def totals(counts):
    fixed, new, remaining = counts
    return dict(
        original=fixed + remaining,
        fixed=fixed,
        new=new,
        remaining=remaining,
        current=new + remaining,
    )


def measure(ds, candidate, keys, private=None, progress=None):
    require_access(ds)
    keys = list(dict.fromkeys(keys))
    if not keys:
        raise ValueError("请先选择已保存案例 / Select saved cases first")
    pending = defaultdict(list)
    rows = {}
    groups = {}
    with opened(ds, candidate) as (db, meta):
        for key in keys:
            with review.archive(key, private) as z:
                info = json.loads(z.read("manifest.json"))
            spec, case = info["spec"], info["case"]
            if spec["dataset"] != ds:
                raise PermissionError("Wrong dataset.")
            if info["key"] != key or [v["n"] for v in info["records"]] != list(
                range(case["first"], case["last"] + 1)
            ):
                raise ValueError("Saved frame manifest incomplete.")
            # A prediction can be a false positive for one class and a miss for another.
            # Combining those error definitions would count it twice.
            direction = "FP" if case["kind"] in ("fp", "cell") else "FN"
            cat = meta["names"][case["cls"]]
            ident = (spec["model"], spec["revision"], cat, direction)
            base = dict(
                reference=spec["model"],
                reference_revision=spec["revision"],
                candidate=candidate,
                candidate_revision=meta["revision"],
                category=cat,
                direction=direction,
            )
            rows[key] = dict(
                **base,
                case_id=key,
                event_id=case.get("event_id"),
                scene=case["scene"],
                first=case["first"],
                last=case["last"],
                evaluated=0,
                requested=len(info["records"]),
                reason="",
                **totals((0, 0, 0)),
            )
            group = groups.setdefault(
                ident, dict(**base, aligned_frames=0, regions=0, **totals((0, 0, 0)))
            )
            group["regions"] += 1
            for rec in info["records"]:
                pending[case["scene"], rec["n"]].append((key, ident, case, rec))
        for step, ((scene, n), entries) in enumerate(sorted(pending.items()), 1):
            unions = {}
            try:
                f, xyz, gt, p, _, _ = review.aligned(db, meta, candidate, scene, n)
            except (ValueError, OSError):
                for key, *_ in entries:
                    rows[key]["reason"] = "scan_unavailable_or_changed"
            else:
                for key, ident, case, rec in entries:
                    target = rows[key]
                    if rec["token"] != f.token:
                        target["reason"] = "identity_changed"
                        continue
                    try:
                        with review.archive(key, private) as z:
                            masks = review.changed(z, rec, case, xyz, gt, p)
                    except (KeyError, OSError, BadZipFile, ValueError):
                        target["reason"] = "mask_or_gt_changed"
                        continue
                    target["evaluated"] += 1
                    for field, value in totals([int(x.sum()) for x in masks]).items():
                        target[field] += value
                    if ident not in unions:
                        unions[ident] = masks
                    else:
                        for acc, mask in zip(unions[ident], masks):
                            np.logical_or(acc, mask, out=acc)
                for ident, masks in unions.items():
                    g = groups[ident]
                    g["aligned_frames"] += 1
                    for field, value in totals([int(x.sum()) for x in masks]).items():
                        g[field] += value
            if progress and (step == len(pending) or step % max(1, len(pending) // 100) == 0):
                progress(step / len(pending))
        complete = 0
        for v in rows.values():
            ok = v["requested"] == v["evaluated"]
            v["status"] = "complete" if ok else "incomplete"
            complete += int(ok)
        return dict(
            dataset=ds,
            candidate=candidate,
            candidate_revision=meta["revision"],
            cases=len(keys),
            scans=len(pending),
            complete=complete,
            incomplete=len(keys) - complete,
            groups=list(groups.values()),
            rows=list(rows.values()),
        )


def run(s, ds, candidate, keys, private=None, progress=None):
    result = measure(ds, candidate, keys, private, progress)
    s.update(
        batch=result,
        retests=sorted(result["rows"], key=lambda v: (-v["new"], -v["remaining"], v["case_id"])),
    )
    return result


def page(result, offset=0, limit=5):
    if offset < 0 or limit < 1:
        raise ValueError("Invalid page")
    size = min(limit, 20)
    data = {k: v for k, v in result.items() if k not in ("rows", "groups")}
    rows = sorted(result["rows"], key=lambda v: (-v["new"], -v["remaining"], v["case_id"]))
    return dict(
        **data,
        groups=result["groups"][offset : offset + size],
        group_count=len(result["groups"]),
        offset=offset,
        rows=rows[offset : offset + size],
        net_worse=sum(v["status"] == "complete" and v["new"] > v["fixed"] for v in rows),
        next_offset=offset + size
        if offset + size < max(len(rows), len(result["groups"]))
        else None,
    )


def reopen(s, entry, changes=False):
    from .agent import route, select
    from .report import prepare

    spec = entry["spec"]
    ds = spec["dataset"]
    require_access(ds)
    now = prepare(
        ds,
        spec["model"],
        spec["rules"],
        spec["scene"],
        spec["start"],
        spec["end"],
        clips=spec.get("clips"),
    )
    if now != {**spec, "version": now["version"]}:
        raise ValueError("原归档已变化，仍可按保存的掩码复测 / Reference changed")
    change = None
    if changes:
        v = next(
            (
                v
                for v in s.get("retests", [])
                if v["case_id"] == entry["key"] and v["status"] == "complete"
            ),
            None,
        )
        if not v:
            raise ValueError("复测未完成 / Complete the retest first")
        with opened(ds, v["candidate"], v.get("candidate_revision")):
            change = dict(
                key=entry["key"],
                model=v["candidate"],
                revision=v.get("candidate_revision"),
            )
    case = entry["case"] if now == spec else {**entry["case"], "id": 0}
    if now != s.get("spec"):
        from .agent import choose
        from .report import report

        batch = s.get("batch")
        results = s.get("retests", [])
        with report(now) as report_data:
            choose(ds, report_data, entry.get("filters", {}))
        if batch:
            s.update(batch=batch, retests=results)
    s.update(spec=now, filters=entry.get("filters", {}), rev=s.get("rev", 0) + 1)
    select(s, entry.get("cursor", -1) if now == spec else -1, case)
    if change:
        s["changes"] = change
    route(ds, "cases")
    return case
