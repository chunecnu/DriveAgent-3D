"""Typed calculations shared by the agent and the command-line reports."""

import numpy as np

from ..public_site import public_site
from .evidence import aligned, camera_views, frame_evidence, masks
from .sources import DEFAULTS, MODELS, TAXONOMY, wm
from .temporal import density, mine, timeline


def category_name(dataset, name):
    if not name:
        return None
    word = name.strip().lower()
    if dataset == "semantickitti":
        from ..semantickitti_errors import class_name

        return class_name("person" if word == "pedestrian" else word)
    if dataset == "waymo":
        return wm.class_name(word)
    from ..semantic_filter import ALIASES

    word = ALIASES.get(word, word).replace("-", "_")
    if word == "person":
        word = "pedestrian"
    if word not in TAXONOMY[dataset]:
        raise ValueError("Unknown nuScenes category.")
    return word


def model_name(dataset, name):
    key = name.strip().lower()
    if key in ("baseline", "rangeproto"):
        return DEFAULTS[dataset][int(key == "rangeproto")]
    options = [m for m in MODELS[dataset] if m.lower() == key]
    if not options:
        options = [
            m
            for m in MODELS[dataset]
            if key and all(t in m.lower() for t in key.replace("·", " ").split())
        ]
    if len(options) != 1:
        raise ValueError("Unknown or ambiguous model. Use an exact archive name.")
    return options[0]


def selected(dataset, models):
    if models is None:
        return DEFAULTS[dataset]
    if len(models) != 2:
        raise ValueError("Give both reference A and candidate B.")
    return tuple(model_name(dataset, m) for m in models)


def scene_name(s, name):
    if name is None:
        return None
    name = name.strip()
    if name in s.scenes:
        return name
    if name.isdecimal() and len(name) <= 6:
        num = int(name)
        if s.dataset == "nuscenes":
            name = f"scene-{num:04d}"
        if s.dataset == "semantickitti":
            name = f"{num:02d}"
        if s.dataset == "waymo" and 1 <= num <= len(s.scenes):
            return s.scenes[num - 1]
    parts = [x for x in s.scenes if name and name in x]
    if len(parts) != 1:
        raise ValueError("Scene absent or ambiguous in the validation index.")
    return parts[0]


def header(s):
    return {
        k: s.meta[k]
        for k in (
            "dataset",
            "models",
            "revision",
            "protocol",
            "instance_source",
            "scenes",
            "total",
            "paired",
        )
    }


def compare(
    s,
    view="summary",
    category=None,
    scene=None,
    *,
    start=None,
    end=None,
    band=None,
    wrong=None,
    limit=10,
):
    scene = scene_name(s, scene)
    category = category_name(s.dataset, category)
    wrong = category_name(s.dataset, wrong)
    if not 1 <= limit <= 100:
        raise ValueError("Invalid result limit.")
    if view not in ("summary", "distance", "confusions") and not category:
        raise ValueError("Select a category first.")
    if (start is not None or end is not None) and view not in (
        "summary",
        "distance",
        "confusions",
    ):
        raise ValueError(
            "Scan interval is supported for summary, distance and confusions."
        )
    if band is not None and view in ("distance", "density", "density_distance"):
        raise ValueError("Use the rows of the requested table to select a band.")
    if wrong is not None and view not in ("confusions", "new_frames"):
        raise ValueError("Select confusions or new_frames for a predicted destination.")
    if wrong and wrong == category:
        raise ValueError("The two categories must differ.")
    out = dict(
        run=header(s),
        view=view,
        scene=scene,
        category=category,
        units="scores in %, B minus A in pp",
    )
    if view in ("summary", "confusions", "distance"):
        stat = s.report(scene, start, end, band)
        out["selection"] = {
            k: stat[k] for k in ("first", "last", "paired", "total", "points", "band")
        }
        if view == "summary":
            out.update(
                {
                    k: stat[k]
                    for k in (
                        "a",
                        "b",
                        "common_classes",
                        "delta_miou",
                        "delta_accuracy",
                        "corrected",
                        "new",
                    )
                }
            )
            out["rows"] = [
                r for r in stat["rows"] if not category or r["category"] == category
            ]
        elif view == "distance":
            out.update(
                distance="3D norm of native XYZ, meters, [low,high)",
                rows=s.distances(category, scene, start, end),
            )
        else:
            rows = [
                r
                for r in stat["transitions"]
                if (not category or r["truth"] == category)
                and (not wrong or r["wrong"] == wrong)
            ]
            out.update(pairs=len(rows), rows=rows[:limit])
    elif view in ("density", "density_distance"):
        out.update(
            distance="horizontal instance center, m",
            rows=density(s, category, scene, by_distance=view == "density_distance"),
        )
    elif view in (
        "opposite",
        "worst_scenes",
        "worst_frames",
        "new_frames",
        "recall_frames",
        "recall_scenes",
    ):
        rows = s.ranking(
            category,
            scene,
            frames=view.endswith("frames"),
            band=band,
            opposite=view == "opposite",
            metric="new"
            if view == "new_frames"
            else "recall"
            if view.startswith("recall")
            else "iou",
            wrong=wrong,
            limit=10**7,
        )
        out.update(
            band=s.ranges[band] if band is not None else None,
            wrong=wrong,
            matches=len(rows),
            rows=rows[:limit],
        )
    else:
        raise ValueError("Invalid analysis.")
    return out


def search(s, categories, scene=None, *, limit=10, **kwargs):
    scene = scene_name(s, scene)
    names = list(dict.fromkeys(category_name(s.dataset, c) for c in categories))
    things = {
        "nuscenes": s.names[:10],
        "semantickitti": s.names[:8],
        "waymo": wm.THINGS,
    }[s.dataset]
    if not names or any(c not in things for c in names):
        raise ValueError("Instance categories: " + ", ".join(sorted(things)))
    results = [mine(s, c, scene, limit=limit, **kwargs) for c in names]
    key = {"severity": "severity", "duration": "span_s", "new": "added"}[
        kwargs.get("sort", "severity")
    ]
    cases = [c for r in results for c in r["cases"]]
    cases.sort(
        key=lambda c: (
            -c[key],
            -c["peak_drop_pp"],
            c["scene"],
            c["first"],
            c["instance"],
        )
    )
    return dict(
        run=header(s),
        scene=scene,
        categories=names,
        filters=kwargs,
        distance="horizontal object center in meters; front is x>0",
        **{k: sum(r[k] for r in results) for k in ("eligible", "segments", "matching")},
        cases=cases[:limit],
    )


def inspect(
    s,
    scene,
    frame,
    category,
    instance=None,
    *,
    kind="boundary",
    threshold=0.95,
    radius=0.2,
    compute=False,
):
    scene = scene_name(s, scene)
    category = category_name(s.dataset, category)
    if not category or not scene:
        raise ValueError("Select a scene and class.")
    if instance is not None:
        instance = str(instance)
    if kind == "temporal":
        if not instance:
            raise ValueError("Select a visible instance.")
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be 0–1")
        result = timeline(s, scene, category, instance, threshold=threshold * 100)
        return dict(run=header(s), **result)
    if frame is None:
        raise ValueError("Select a frame.")
    if instance is not None and not len(
        s.point_indices(scene, frame, category, instance)
    ):
        raise ValueError("No unambiguous points of this instance on this frame.")
    if kind == "boundary":
        return dict(
            run=header(s),
            **frame_evidence(
                s, scene, frame, category, instance=instance, radius=radius
            ),
        )
    if public_site():
        raise PermissionError("Diagnostic passes and photos are workstation-only.")
    scan, xyz, gt, a, b, _ = aligned(s, scene, frame)
    areas = masks(s, scan, xyz, gt, a, b, category, instance)
    result = dict(
        scene=scene,
        frame=frame,
        category=category,
        instance=instance,
        dataset=s.dataset,
    )
    if kind == "camera":
        if s.dataset != "nuscenes":
            raise ValueError("Camera calibration requires nuScenes.")
        hits = areas["new"]
        views = camera_views(scan, xyz[hits])
        return dict(
            **result,
            run=header(s),
            new=int(hits.sum()),
            views=[dict(camera=c, projected=n, offset_s=t) for c, n, t, _ in views],
            note="Projection only. Fields of view can overlap. Occlusion unknown.",
        )
    if kind not in ("confidence", "features"):
        raise ValueError("Invalid diagnostic mode.")
    from .probes import describe, probe

    result["protocol"] = "local one-view, seed 42. Independent of archive scores."
    for side in ("a", "b"):
        data, metadata = probe(s, scene, frame, side, compute=compute)
        scores = describe(
            data,
            gt,
            category_id=s.names.index(category),
            selection=areas["truth"],
            threshold=threshold,
        )
        if kind == "features":
            # Compare feature means in each checkpoint's own feature space.
            z = data["features"][data["inverse"][areas["truth"]]].astype(float)
            correct = data["top2"][areas["truth"], 0] == s.names.index(category)
            scores["channels"] = int(z.shape[1])
            scores["centroid_cosine"] = None
            if correct.any() and not correct.all():
                x, y = z[correct].mean(0), z[~correct].mean(0)
                norm = np.linalg.norm(x) * np.linalg.norm(y)
                scores["centroid_cosine"] = (
                    float(x @ y / norm) if norm > 1e-10 else None
                )
        result[side] = dict(**metadata, **scores)
    return result
