"""Build a camera-free paired nuScenes diagnostic archive from validated exports.

PYTHONPATH=. python tools/build_joint_review.py DETSEG_ROOT DEST.
The frame ordinal references DriveAgent's existing nuScenes cloud packs only.
"""

from pathlib import Path
import argparse
import base64
import gzip
import json
import math
from collections import Counter, defaultdict
import ijson
import numpy as np
from drive_agent_3d.detection_data import CATEGORY
from drive_agent_3d.nuscenes_classes import NAMES, RAW_TO_TRAIN


def read(p):
    return json.loads(p.read_bytes())


def items(path):
    with path.open("rb") as file:
        yield from ijson.kvitems(file, "results", use_float=True)


def dump(path, obj):
    with gzip.GzipFile(filename=str(path), mode="wb", compresslevel=4, mtime=0) as f:
        f.write(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode())


def rotation(b):
    q = np.asarray(b["rotation"])
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def unpack_box(b, pose):
    xyz = pose[:, :3].T @ (np.asarray(b["translation"]) - pose[:, 3])
    rot = pose[:, :3].T @ rotation(b)
    w, length, h = b["size"]
    return [
        round(float(v), 4)
        for v in (
            xyz[0],
            xyz[1],
            length,
            w,
            math.atan2(rot[1, 0], rot[0, 0]),
            xyz[2],
            h,
        )
    ]


def pos_key(b):
    return tuple(b["translation"]) + (b.get("tracking_name", b.get("detection_name")),)


def tracks(path):
    return {
        k: {pos_key(t): int(t["tracking_id"].split("-")[-1]) for t in v}
        for k, v in items(path)
    }


def models(path, track_files):
    m = [tracks(t) for t in track_files]
    out = {}
    for k, boxes in items(path):
        if k in out:
            raise ValueError("duplicate prediction frame")
        rows = []
        for b in boxes:
            if b["sample_token"] != k:
                raise ValueError("inconsistent frame")
            if b["detection_score"] < 0.1:
                continue
            b["ids"] = [v[k].get(pos_key(b), 0) for v in m]
            rows.append(b)
        if any(
            sum(bool(r["ids"][j]) for r in rows) != len(d[k]) for j, d in enumerate(m)
        ):
            raise ValueError(f"unresolved link to track in {k}")
        out[k] = rows
    if any(set(v) != set(out) for v in m):
        raise ValueError("incomplete tracks")
    return out


def associate(objects, pred, pose):
    # Independent operational audit. Fixed score >=.45, same-class XY <2m,
    # followed by low-score support for track inspection only.
    hits = {}
    fp = []
    low = {}
    unclaimed = set(range(len(objects)))
    for b in sorted(pred, key=lambda v: -v["detection_score"]):
        c = NAMES.index(b["detection_name"])
        score = b["detection_score"]
        xy = b["translation"][:2]
        cand = sorted(
            (math.dist(xy, objects[i]["translation"][:2]), i)
            for i in unclaimed
            if objects[i]["c"] == c
        )
        d, i = cand[0] if cand else (math.inf, None)
        data = [round(score, 6), *unpack_box(b, pose), b["ids"]]
        if d < 2:
            unclaimed.remove(i)
            (hits if score >= 0.45 else low)[i] = data
        elif score >= 0.45:
            duplicate = any(
                g["c"] == c and math.dist(xy, g["translation"][:2]) < 2 for g in objects
            )
            fp.append([c, data, duplicate])
    used = set()
    for i, o in enumerate(objects):
        if i in hits:
            continue
        alt = [
            (math.dist(o["ego"][:2], b[1:3]), j)
            for j, (c, b, dup) in enumerate(fp)
            if not dup and c != o["c"] and j not in used
        ]
        if alt and min(alt)[0] < 1:
            j = min(alt)[1]
            o["alt"].append(fp[j][0])
            used.add(j)
        else:
            o["alt"].append(-1)
    for i in hits:
        objects[i]["alt"].append(-1)
    return {**hits, **low}, fp


def hist(labels):
    cnt = np.bincount(labels, minlength=16)
    return [int(i + 16 * cnt[i]) for i in np.flatnonzero(cnt)]


def run(root, dest):
    raw = root / "data/nuscenes/raw"
    meta = raw / "v1.0-trainval"
    single = root / "exp/detseg/eval_joint_epoch_050"
    v = root / "exp/temporal/v2/nuscenes"
    temporal = v / "train/nu10_e50_4090/val_050"
    replay = v / "replay/causal_e50"
    reports = [read(x / "report.json") for x in (single, temporal)]
    if not all(x["official"] and x["samples"] == 6019 for x in reports):
        raise ValueError("full snapshots required")
    dest.mkdir(exist_ok=True, parents=True)
    frames = json.loads(
        gzip.decompress(Path("docs/archive/nuscenes/frames.dap").read_bytes())
    )
    scenes = {x["token"]: x["name"] for x in read(meta / "scene.json")}
    cats = {x["token"]: CATEGORY.get(x["name"]) for x in read(meta / "category.json")}
    kinds = {
        x["token"]: cats[x["category_token"]] for x in read(meta / "instance.json")
    }
    filemap = {
        int(q.name.split("__")[-1].split(".")[0]): q
        for q in (raw / "samples/LIDAR_TOP").glob("*.bin")
    }
    rows = {}
    for line in (temporal / "frames.jsonl").open("rb"):
        r = json.loads(line)
        t = round(r["stamp"] * 1e6)
        if t in rows or any(h["ns"] >= r["stamp_ns"] for h in r["history"]):
            raise ValueError("invalid causal history")
        rows[t] = (
            scenes[r["scene"]],
            r["token"],
            r["lidar_token"],
            np.asarray(r["pose"]),
            len(r["history"]),
        )
    keys = {r[1] for r in rows.values()}
    if len(keys) != len(frames) or len(keys) != 6019:
        raise ValueError("wrong frame universe")
    truth = defaultdict(list)
    with (meta / "sample_annotation.json").open("rb") as f:
        for a in ijson.items(f, "item", use_float=True):
            key = a["sample_token"]
            if key not in keys:
                continue
            name = kinds[a["instance_token"]]
            a["c"] = NAMES.index(name) if name else -1
            truth[key].append(a)
    print("Zero-annotation frames", len(keys - set(truth)), flush=True)
    print("Loading frozen detections and causal tracking", flush=True)
    A = models(
        single / "results_nusc.json",
        [replay / (x + ".json") for x in ["legacy", "high_only", "online"]],
    )
    B = models(
        temporal / "results_nusc.json",
        [temporal / "tracking_nusc.json", temporal / "confirmed_nusc.json"],
    )
    if set(A) != keys or set(B) != keys:
        raise ValueError("prediction coverage mismatch")
    linked = defaultdict(dict)
    for line in (replay / "pairs.jsonl").open("rb"):
        d = json.loads(line)
        linked[d["token"]][d["instance"]] = [
            int(d[x] == "switch") for x in ("legacy", "high_only", "v2")
        ]
    samples = []
    ids = {}
    previous = {}
    cloud = []
    counter = Counter()
    for index, (scene, n, ts, count, ego) in enumerate(frames):
        t = round(ts * 1e6)
        sc, key, token, pose, past = rows[t]
        if sc != scene:
            raise ValueError("scene mismatch")
        mat = np.array(ego).reshape(3, 4)
        xyz = np.fromfile(filemap[t], np.float32).reshape(-1, 5)[:, :3]
        lbl = token + "_lidarseg.bin"
        gt = RAW_TO_TRAIN[np.fromfile(raw / "lidarseg/v1.0-trainval" / lbl, np.uint8)]
        seg = [
            np.fromfile(d / "lidarseg/val" / lbl, np.uint8).astype(np.int16) - 1
            for d in (single, temporal)
        ]
        if any(len(x) != count for x in [xyz, gt, *seg]) or any(
            x.min() < 0 or x.max() > 15 for x in seg
        ):
            raise ValueError("point alignment")
        world = xyz @ pose[:3, :3].T + pose[:3, 3]
        local = (world - mat[:, 3]) @ mat[:, :3]
        order = np.argsort(world[:, 0])
        sorted_x = world[order, 0]
        overlaps = np.zeros(count, np.int16)
        objects = []
        for g in truth.pop(key, []):
            center = g["translation"]
            w, length, h = g["size"]
            radius = math.sqrt(length * length + w * w + h * h) * 0.5 + 1e-7
            lo, hi = np.searchsorted(sorted_x, [center[0] - radius, center[0] + radius])
            ix = order[lo:hi]
            rot = rotation(g)
            picked = ix[
                (
                    np.abs((world[ix] - center) @ rot)
                    <= (np.array([length, w, h]) * 0.5 + 1e-9)
                ).all(axis=1)
            ]
            overlaps[picked] += 1
            if g["c"] < 0 or g["num_lidar_pts"] + g["num_radar_pts"] == 0:
                continue
            g.update(ego=unpack_box(g, mat), alt=[], ix=picked)
            objects.append(g)
        m, fp = associate(objects, A.pop(key), mat)
        u, fp2 = associate(objects, B.pop(key), mat)
        out = []
        points = []
        last = {}
        for i, g in enumerate(objects):
            c = g["c"]
            uid = g["instance_token"]
            oid = ids.setdefault(uid, len(ids))
            ix = g["ix"]
            mask = ix[(overlaps[ix] == 1) & (gt[ix] == c)]
            z = g["translation"][:2]
            near = min(
                (
                    math.dist(z, b["translation"][:2])
                    for b in objects
                    if b is not g and b["c"] == c and b["num_lidar_pts"] > 0
                ),
                default=999,
            )
            d = math.dist(z, pose[:2, 3])
            speed = closing = None
            if (scene, uid) in previous:
                stamp, prev, d0 = previous[(scene, uid)]
                dt = ts - stamp
                if 0 < dt <= 0.8:
                    speed = round(math.dist(prev, z) / dt, 3)
                    closing = round((d0 - d) / dt, 3)
            last[(scene, uid)] = (ts, z, d)
            pair = linked[key].get(uid)
            out.append(
                [
                    c,
                    oid,
                    g["ego"],
                    len(mask),
                    hist(seg[0][mask]),
                    hist(seg[1][mask]),
                    m.get(i),
                    u.get(i),
                    g["alt"],
                    round(near, 4),
                    speed,
                    g["num_lidar_pts"],
                    int(g["visibility_token"] or 0),
                    closing,
                    pair,
                    round(d, 5),
                ]
            )
            counter["pairs"] += int(pair is not None)
            counter["points"] += len(mask)
            if len(mask):
                # Centimetre coordinates delta coded. Prediction nibbles follow the same ordering.
                coords = np.rint(local[mask] * 100).astype("<i2")
                points.extend(
                    [
                        np.diff(col, prepend=np.int16(0)).astype("<i2").tobytes()
                        for col in coords.T
                    ]
                )
                points.append((seg[0][mask] * 16 + seg[1][mask]).astype("u1").tobytes())
        previous = last
        samples.append([scene, n, ts, past, out, fp, fp2])
        cloud.append(base64.b64encode(b"".join(points)).decode())
        if index % 32 == 31 or index + 1 == len(frames):
            dump(dest / f"{index // 32}.dap", cloud)
            cloud = []
        if index % 500 == 0:
            print(index, scene, counter, flush=True)
    print(counter, flush=True)
    if counter["pairs"] != sum(len(x) for x in linked.values()):
        raise ValueError("pair mapping failed")
    info = [
        {
            k: v
            for k, v in obj.items()
            if k in ("mIoU", "mAP", "NDS", "tracking", "sha256", "checkpoint_sha256")
        }
        for obj in reports
    ]
    dump(
        dest / "review.dap",
        dict(version=1, frames=samples, uids=list(ids), names=NAMES, reports=info),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    run(args.root, args.dest)
