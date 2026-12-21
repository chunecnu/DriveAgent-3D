"""Publish compact snapshots for the public examples. Run after updating the archives."""

import base64
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from drive_agent_3d import quick_examples as quick
from drive_agent_3d.seg_eval.audit import (
    agent, catalog, impact, impact_agent, impact_evidence, incidents, motion_agent,
    motion_export, report,
)

TARGET = Path(__file__).resolve().parents[1] / "docs/badcase/examples/quick"
PUBLIC = ("rider", "pedestrian", "recovery", "dedup", "impact", "approach", "crossing")


def row(db, meta, spec, event, n):
    model = spec["model"]
    scene, uid = event["scene"], event["uid"]
    _, xyz, gt, pred, ego, _ = catalog.aligned(db, meta, model, scene, n)
    names = meta["names"]
    category = event["category"]
    cls = names.index(category)
    ids = catalog.indices(db, scene, n, cls, uid)
    if not len(ids) or not np.all(gt[ids] == cls):
        raise ValueError(f"Unverified target at {scene}/{n}")
    wrong = ids[pred[ids] != cls]
    bg = wrong[~np.isin(pred[wrong], [i for i, name in enumerate(names) if name in impact.ACT])]
    pos = (xyz @ ego[:3, :3].T + ego[:3, 3])[:, :2]
    hx, hy = pos[wrong].T
    obs = dict(n=n, gt=len(ids), hits=len(ids) - len(wrong), missed=len(wrong),
               errors=dict(Counter(names[i] for i in pred[wrong]).most_common()),
               corridor=int(((hx > 0) & (hx <= 30) & (abs(hy) <= 2)).sum()))
    return obs, impact_evidence.render(pos, ids, wrong, bg)


def snapshot(key, folder):
    ex = quick.EXAMPLES[key]
    if ex.dataset not in (quick.SK, quick.NU) or key not in PUBLIC:
        raise ValueError("Restricted dataset")
    return _snapshot(key, folder, ex)


def _snapshot(key, folder, ex):
    quick.launch(key)
    s = agent.state(ex.dataset)
    spec = s["spec"]
    data = dict(dataset=quick.LABELS[ex.dataset], model=spec["model"], revision=spec["revision"][:12],
                questions=quick.suggested(ex, False), frames=[], title=ex.title[0])
    if ex.tab == "events":
        result = s["event_result"]
        event = result["events"][0]
        with report.report(spec) as r:
            lead = incidents.row(r, event)
            event = dict(event, category=lead["category"], uid=lead["instance"])
        data.update(summary=result["summary"], event=lead, report="pedestrian-events.pdf")
    elif ex.tab == "impact":
        d = s["impact_result"]
        if ex.dataset == quick.WM:
            from drive_agent_3d.seg_eval.audit.impact_report import export
            event = s["impact_selection"]
            if not ex.matches(event):
                raise ValueError("Wrong representative")
            data.update(event=event, report="waymo-impact.pdf")
            (folder / data["report"]).write_bytes(export(d, "pdf"))
        else:
            event = impact_agent.representative(d, 1)
            data.update(summary=impact_agent.summary(d), topic=d["topics"][0], event=event,
                        report="../nuscenes-impact.pdf")
    else:
        out = s["motion_result"]
        event = out["events"][s["motion_rank"]]
        clip = s["motion_clip"]
        if key in ("recovery", "pedestrian"):
            from drive_agent_3d.seg_eval.audit.motion_evidence import evidence
            clip = evidence(out, event, radius=8) if key == "recovery" else evidence(out, event, n=18, radius=9)
            s["motion_clip"] = clip
        detail = motion_agent.frame_details(s, out, s["motion_rank"], ex.focus)
        data.update(event=event, speeds=motion_agent.speed_summary(out),
                    life=clip["life"], recovery=detail["recovery"], stability=detail["stability"],
                    trajectory=detail["trajectory"])
    focus = event["focus"]
    data.update(category=event["category"], scene=event["scene"], uid=event["uid"], focus=focus)
    with catalog.opened(ex.dataset, spec["model"], spec["revision"]) as (db, meta):
        if ex.tab == "motion":
            for packet in clip["frames"]:
                n = packet["n"]
                v = clip["rows"][n - clip["rows"][0]["n"]]
                details = {k: v[k] for k in ("n", "distance", "x", "y", "time", "lateral",
                           "longitudinal", "ego", "speed", "closing", "hits", "tags")}
                details.update(gt=v["points"], missed=v["points"] - v["hits"],
                               errors=dict(packet["errors"]),
                               parts={k: b["missed"] for k, b in packet["parts"].items()})
                data["frames"].append(details)
                image = motion_export.image({**clip, "frames": [packet]}, False, mark_target=True)
                (folder / f"{key}-{n}.png").write_bytes(base64.b64decode(image.split(",")[1]))
        else:
            for n in range(max(event["first"], focus - 1), min(event["last"], focus + 1) + 1):
                frame, image = row(db, meta, spec, event, n)
                data["frames"].append(frame)
                (folder / f"{key}-{n}.png").write_bytes(base64.b64decode(image.split(",")[1]))
    return data


def comparison(folder):
    """Confirm the published five-way table still matches the original labels."""
    import csv

    data = json.loads((folder / "pedestrian.json").read_text())
    frames = {r["n"]: r for r in data["frames"] if 9 <= r["n"] <= 27}
    with (TARGET.parent / "scene-0931.csv").open(encoding="utf-8-sig") as f:
        table = list(csv.DictReader(f))
    archives = list(dict.fromkeys(r["模型归档"] for r in table))
    if len(archives) != 5 or len(frames) != 19 or len(table) != 95:
        raise ValueError("Incomplete comparison")
    for model in archives:
        with catalog.opened(quick.NU, model) as (db, meta):
            for n, item in frames.items():
                source, = [r for r in table if r["模型归档"] == model and int(r["帧"]) == n]
                _, _, gt, pred, _, _ = catalog.aligned(db, meta, model, data["scene"], n)
                cls = meta["names"].index(data["category"])
                ids = catalog.indices(db, data["scene"], n, cls, data["uid"])
                hist = Counter(meta["names"][i] for i in pred[ids])
                values = [hist[k] for k in ("pedestrian", "manmade", "vegetation")]
                if (len(ids) != item["gt"] or len(ids) != int(source["真值点"]) or
                        not np.all(gt[ids] == cls) or sum(values) != len(ids) or
                        values != [int(source[k]) for k in ("行人命中点", "人造物", "植被")]):
                    raise ValueError("Mismatch in shared pedestrian evidence")
                item.setdefault("comparison", []).append(values)
    data.update(title="五组预测都漏掉了这名行人吗？", focus=20, frames=list(frames.values()),
                comparison_order=archives, columns=["pedestrian", "manmade", "vegetation"],
                questions=["对照五份预测，当前帧每份分别有多少命中、错成人造物和植被的点？",
                           "这 18 帧全在 30 米以内吗？说明时间、距离和统计口径。",
                           "比较第 27 帧五份预测的命中和召回，是否足以确认稳定恢复？"])
    for field in ("speeds", "life", "recovery", "event", "model", "revision"):
        data.pop(field, None)
    return data


def paired_waymo():
    """Never put device-only assets in the Pages source tree."""
    from deploy.study_questions import PRIVATE_ROOT, PAIRED

    PRIVATE_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (TARGET.parents[2].resolve() in PRIVATE_ROOT.resolve().parents or
            PRIVATE_ROOT.resolve() != Path(__file__).resolve().parents[1] / ".runtime/paired-studies"):
        raise ValueError("Non-private output directory")
    with TemporaryDirectory(dir=PRIVATE_ROOT) as tmp:
        folder = Path(tmp)
        for key in PAIRED:
            ex = quick.EXAMPLES[key]
            if ex.dataset != quick.WM:
                raise ValueError("Unexpected dataset")
            with patch.object(agent.st, "session_state", {}):
                d = _snapshot(key, folder, ex)
            (folder / (key+".json")).write_text(json.dumps(
                d, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=lambda v: v.item()))
        for path in folder.iterdir():
            path.replace(PRIVATE_ROOT / path.name)


def main():
    import argparse
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--paired-waymo", action="store_true", help="Only prepare the private device cache.")
    if args.parse_args().paired_waymo:
        return paired_waymo()
    with TemporaryDirectory(dir=TARGET) as tmp:
        temp = Path(tmp)
        for key in (*PUBLIC, "compare"):
            with patch.object(agent.st, "session_state", {}):
                data = comparison(temp) if key == "compare" else snapshot(key, temp)
            content = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                                 default=lambda obj: obj.item()).encode()
            (temp / f"{key}.json").write_bytes(content)
            print(key, len(data["frames"]), hashlib.sha256(content).hexdigest()[:12])
        for path in temp.iterdir():
            path.replace(TARGET / path.name)


if __name__ == "__main__":
    main()
