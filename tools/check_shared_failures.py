"""Reproduce the nuScenes shared pedestrian failure study from local archives."""

import argparse
from collections import Counter, defaultdict
import json

import numpy as np

from drive_agent_3d.seg_eval.audit import catalog, impact, motion, report
from drive_agent_3d.seg_eval.temporal import max_gap, segments


DATASET = "nuscenes"
CATEGORY = "pedestrian"
EXAMPLE = ("scene-0931", "5cc27ac5ca6246f69a2f7512a68f8eca")


def observations(model):
    with catalog.opened(DATASET, model) as (db, meta):
        spec = report.spec_for(DATASET, model, meta)
        environment = [
            i for i, name in enumerate(meta["names"]) if name not in impact.ACT
        ]
        out = {}
        for run in motion.load_runs(db, meta, spec, motion.Query(CATEGORY)):
            for v in run:
                key = (v["scene"], v["uid"], v["n"])
                if key in out:
                    raise ValueError(f"Duplicate observation: {key}")
                out[key] = {
                    "n": v["n"],
                    "time": v["time"],
                    "distance": v["distance"],
                    "points": v["points"],
                    "hits": v["hits"],
                    "environment": int(v["hist"][environment].sum()),
                }
        return out


def summarize(by_model, distance, minimum, *, min_points=1):
    """Apply the point floor before grouping, so sparse frames never bridge two runs."""
    if type(min_points) is not int or min_points < 1:
        raise ValueError("Expected a positive minimum number of points.")
    common = set.intersection(*(set(rows) for rows in by_model.values()))
    reference = next(iter(by_model.values()))
    eligible = set()
    failed = defaultdict(list)
    for key in sorted(common):
        base = reference[key]
        rows = [by_model[model][key] for model in by_model]
        for row in rows:
            if (
                base["points"] != row["points"]
                or not np.isclose(base["distance"], row["distance"])
                or abs(base["time"] - row["time"]) > 1e-6
            ):
                raise ValueError(f"Observation mismatch: {key}")
        if not 0 <= base["distance"] < distance or base["points"] < min_points:
            continue
        eligible.add(key[:2])
        if all(
            row["hits"] == 0 and row["environment"] == row["points"] for row in rows
        ):
            failed[key[:2]].append(base)
    episodes = [
        (obj, span)
        for obj, rows in failed.items()
        for span in segments(rows, max_gap(DATASET))
        if len(span) >= minimum
    ]
    return {
        "models": list(by_model),
        "observations_by_model": {m: len(rows) for m, rows in by_model.items()},
        "common_observations": len(common),
        "distance_lt_m": distance,
        "minimum_frames": minimum,
        "eligible_instances": len(eligible),
        "shared_episodes": len(episodes),
        "affected_instances": len({key for key, _ in episodes}),
        "affected_scenes": len({key[0] for key, _ in episodes}),
        "episode_observations": sum(len(span) for _, span in episodes),
        "episode_gt_points": sum(v["points"] for _, span in episodes for v in span),
    }


def verify_example(by_model):
    scene, uid = EXAMPLE
    combined = []
    for model, rows in by_model.items():
        hist = Counter()
        counts = []
        times = []
        distances = []
        with catalog.opened(DATASET, model) as (db, meta):
            c = meta["names"].index(CATEGORY)
            for n in range(9, 27):
                row = rows[(scene, uid, n)]
                _, _, gt, pred, _, _ = catalog.aligned(db, meta, model, scene, n)
                ix = catalog.indices(db, scene, n, c, uid)
                if len(ix) != row["points"] or not np.all(gt[ix] == c):
                    raise ValueError(f"Index mismatch for {model} frame {n}")
                counts.append(len(ix))
                times.append(row["time"])
                distances.append(row["distance"])
                for value, count in zip(*np.unique(pred[ix], return_counts=True)):
                    hist[meta["names"][int(value)]] += int(count)
            if any(not 0 < b - a <= max_gap(DATASET) for a, b in zip(times, times[1:])):
                raise ValueError("The example contains a time gap")
        points = sum(counts)
        if sum(hist.values()) != points:
            raise ValueError("Example point coverage mismatch")
        combined.append(
            {
                "model": model,
                "frames": len(counts),
                "seconds": times[-1] - times[0],
                "first_distance": distances[0],
                "last_distance": distances[-1],
                "gt_points": points,
                "recall": hist[CATEGORY] / points,
                "prediction": dict(hist),
            }
        )
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", action="append", help="Repeat to select exact archive names"
    )
    parser.add_argument("--distance", type=float, default=30)
    parser.add_argument("--minimum", type=int, default=3)
    parser.add_argument(
        "--min-points", type=int,
        help="Minimum associated GT points per observation (default 1). "
             "Applies to the search, not the fixed --verify-example window.",
    )
    parser.add_argument(
        "--verify-example",
        action="store_true",
        help="Check original points for scene-0931, frames 9–26",
    )
    args = parser.parse_args()
    if args.min_points is not None and args.min_points < 1:
        parser.error("--min-points must be a positive integer")
    models = list(dict.fromkeys(args.model or catalog.registry(DATASET)))
    if (
        len(models) < 2
        or not np.isfinite(args.distance)
        or args.distance <= 0
        or args.minimum < 1
    ):
        parser.error(
            "Select at least two models, a positive finite distance and at least one frame"
        )
    by_model = {name: observations(name) for name in models}
    result = summarize(by_model, args.distance, args.minimum, min_points=args.min_points or 1)
    if args.min_points is not None:
        result["minimum_points"] = args.min_points
    if args.verify_example:
        result["example"] = verify_example(by_model)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
