"""Durable instance cases. A point is identified by sequence, native scan and native row."""

import hashlib
import json
import os
import re
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from .semantickitti import MODELS, NAMES, read_panoptic_scan, read_prediction
from .semantickitti_inference import ASSETS, GPU_MODELS, model_files, output_paths, run_window
from .semantickitti_review import (
    GPU_PREFIX, POINT_RECORD, InstanceReview, prediction_paths, scan_signature,
)

from .public_site import public_site

CASE_DIR = Path(__file__).resolve().parents[1] / "cases/semantickitti"
WEIGHT_DIR = ASSETS / "retest_weights"
CASE_ID = re.compile(r"sk-[0-9a-f]{20}")


def case_directory():
    if not public_site():
        return CASE_DIR
    import streamlit as st

    if "public_case_folder" not in st.session_state:
        root = Path(__file__).resolve().parents[1] / ".runtime/public/cases"
        root.mkdir(parents=True, exist_ok=True)
        st.session_state.public_case_folder = TemporaryDirectory(dir=root, prefix="visitor-")
    return Path(st.session_state.public_case_folder.name)


def _pack(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def save_case(review):
    if review.retest:
        raise ValueError("请选择原始双模型对比来保存基准。")
    if len(review.models) != 2 or not getattr(review, "evidence", None):
        raise ValueError("请先运行一次连续实例的双模型对比，再保存该次结果。")
    if not any(r["delta_pp"] is not None for r in review.rows.values()):
        raise ValueError("这段回放缺少两个模型都有预测的可见实例帧。")
    meta = dict(version=1, sequence=review.sequence, category=review.category, instance_id=review.instance_id,
                scans=list(review.rows), models=list(review.models), rows=list(review.rows.values()),
                signatures=[review.evidence[n][0] for n in review.rows], peak=review.peak, ties=review.ties)
    packed = _pack(meta)
    digest = hashlib.sha256(packed)
    arrays = {}
    for scan in review.rows:
        record = review.evidence[scan][1]
        digest.update(record.tobytes())
        arrays[str(scan)] = record
    case_id = "sk-" + digest.hexdigest()[:20]
    folder = case_directory()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (case_id + ".npz")
    if not path.exists():
        # Publish a complete archive once, even when two sessions save together.
        with NamedTemporaryFile(dir=folder, delete=False) as pending:
            try:
                np.savez_compressed(pending, metadata=np.frombuffer(packed, np.uint8), **arrays)
                pending.flush()
                os.fsync(pending.fileno())
                try:
                    os.link(pending.name, path)
                except FileExistsError:
                    pass
            finally:
                Path(pending.name).unlink(missing_ok=True)
    return case_id


def _archive(case_id):
    if not isinstance(case_id, str) or not CASE_ID.fullmatch(case_id):
        raise ValueError("无效案例编号，请从案例库选择。")
    path = case_directory() / (case_id + ".npz")
    if not path.is_file():
        raise ValueError(f"案例 {case_id} 不存在。")
    return np.load(path, allow_pickle=False)


def _metadata(archive):
    meta = json.loads(archive["metadata"].tobytes())
    if meta.get("version") != 1 or not re.fullmatch(r"[0-9]{2}", meta["sequence"]):
        raise ValueError("案例格式或序列编号无效。")
    return meta


def list_cases(sequence=None):
    cases = []
    for path in sorted(case_directory().glob("sk-*.npz")):
        with _archive(path.stem) as archive:
            meta = _metadata(archive)
        if sequence is None or meta["sequence"] == sequence:
            cases.append(dict(case_id=path.stem, sequence=meta["sequence"], category=meta["category"],
                              instance_id=meta["instance_id"], first=meta["scans"][0], last=meta["scans"][-1],
                              frames=len(meta["scans"]), models=meta["models"]))
    return cases


def retest_checkpoints():
    """Only project-installed weights paired with a known 19-class architecture are executable."""
    found = {GPU_PREFIX + model: model_files(model) for model in GPU_MODELS}
    for model, (template, _) in GPU_MODELS.items():
        config = model_files(model)[0]
        for weight in sorted((WEIGHT_DIR / template).glob("*_epoch*.pth")):
            match = re.fullmatch(r"(.+)_epoch([0-9]+)", weight.stem)
            if match and weight.is_file():
                name = f"本机权重 · {template}/{weight.stem}"
                found[name] = config, weight, int(match[2])
    return found


@lru_cache(maxsize=64)
def _sha256(path, identity):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def file_revision(path):
    st = path.stat()
    return _sha256(path, (st.st_dev, st.st_ino, st.st_ctime_ns, st.st_mtime_ns, st.st_size))


def _candidate(folder, scans, model):
    if model in MODELS:
        return prediction_paths(folder, scans, model), {"source": "已归档逐点预测"}
    files = retest_checkpoints().get(model)
    if files is None:
        raise ValueError("未找到该复测模型，请选择归档预测或已安装的本机权重。")
    config, weight, epoch = files
    version = file_revision(weight), file_revision(config)
    outputs = output_paths(folder, scans, model, files=files, revision="/".join(version))
    run_window(folder, model, outputs, files=files)
    if version != (file_revision(weight), file_revision(config)):
        raise ValueError("推理期间权重或配置发生了变化，请重新复测。")
    return outputs, dict(source="本机 GPU 推理", weight_sha256=version[0], config_sha256=version[1], epoch=epoch)


def load_case(root, case_id, *, candidate=None, reference="B"):
    if reference not in ("A", "B"):
        raise ValueError("旧模型请选择保存时的 A 或 B。")
    with _archive(case_id) as archive:
        meta = _metadata(archive)
        scans = meta["scans"]
        records = {n: archive[str(n)] for n in scans}
    folder = root / meta["sequence"]
    class_id = NAMES.index(meta["category"])
    rows = {row["scan"]: row.copy() for row in meta["rows"]}
    evidence, changes = {}, {}
    for n, signature in zip(scans, meta["signatures"], strict=True):
        points, truth, ids = read_panoptic_scan(folder, n)
        idx = np.flatnonzero((truth == class_id) & (ids == meta["instance_id"])) if ids is not None else np.empty(0, int)
        record = records[n]
        if (record.dtype != POINT_RECORD or scan_signature(points, idx, ids is not None) != signature
                or not np.array_equal(record["index"], idx)):
            raise ValueError(f"扫描 {n:06d} 的点序或实例标注与保存时不一致。请检查数据版本。")
        evidence[n] = signature, record
        if rows[n]["delta_pp"] is not None:
            a, b = record["a"] == class_id, record["b"] == class_id
            changes[n] = record["index"][~a & b], record["index"][a & ~b]
    review = InstanceReview(folder.name, meta["category"], meta["instance_id"], scans[0], len(scans)-1,
                            tuple(meta["models"]), rows, changes, meta["peak"], meta["ties"],
                            meta["peak"] if meta["peak"] is not None else scans[0], evidence, case_id)
    if candidate is None:
        return review

    side = reference.lower()
    eligible = [n for n in scans if rows[n][f"correct_{side}"] is not None]
    if not eligible:
        raise ValueError(f"案例中没有旧模型 {reference} 的有效实例预测。")
    paths, provenance = _candidate(folder, eligible, candidate)
    changes.clear()
    totals = dict(previous_missed=0, fixed=0, still_missed=0, newly_missed=0, comparable_points=0)
    newly_as = np.zeros(len(NAMES), dtype=np.int64)
    gaps = {}
    for n in scans:
        row, record = rows[n], records[n]
        old_count, old_recall = row[f"correct_{side}"], row[f"recall_{side}"]
        row.update(correct_a=old_count, recall_a=old_recall, correct_b=None, recall_b=None,
                   delta_pp=None, corrected=None, regressed=None, previous_missed=None, still_missed=None)
        if not row["points"]:
            continue
        if old_count is None or not paths[n].is_file():
            row["status"] = "缺少旧模型快照预测" if old_count is None else "缺少复测预测"
            continue
        size = (folder / "velodyne" / f"{n:06d}.bin").stat().st_size // 16
        indices = record["index"]
        new_labels = read_prediction(paths[n], size)[indices]
        old, new = record[side] == class_id, new_labels == class_id
        fixed, introduced = ~old & new, old & ~new
        changes[n] = indices[fixed], indices[introduced]
        old_misses, repaired, added = len(old)-old_count, int(fixed.sum()), int(introduced.sum())
        destinations = np.bincount(new_labels[introduced], minlength=len(NAMES))
        newly_as += destinations
        row.update(status="可见", correct_b=int(new.sum()), recall_b=100*int(new.sum())/len(old),
                   delta_pp=100*(repaired-added)/len(old), corrected=repaired, regressed=added,
                   previous_missed=old_misses, still_missed=old_misses-repaired,
                   newly_missed_as={NAMES[i]:int(destinations[i]) for i in destinations.nonzero()[0]})
        totals["previous_missed"] += old_misses
        totals["fixed"] += repaired
        totals["still_missed"] += old_misses-repaired
        totals["newly_missed"] += added
        totals["comparable_points"] += len(old)
        gaps[n] = Fraction(abs(repaired-added), len(old))
    if not gaps:
        raise ValueError("复测模型与旧快照没有可比较的实例帧，请核对预测覆盖范围。")
    review.models = (f"快照 {reference} · {meta['models'][0 if reference == 'A' else 1]}", candidate)
    review.peak = max(gaps, key=gaps.get)
    review.ties = sum(g == gaps[review.peak] for g in gaps.values())
    review.focus = max(gaps, key=lambda n: (rows[n]["regressed"], rows[n]["corrected"]))
    review.retest = dict(reference=reference, saved_models=meta["models"], candidate=candidate,
                         **provenance, **totals, eligible_frames=len(eligible), comparable_frames=len(gaps),
                         repair_percent=100*totals["fixed"]/totals["previous_missed"] if totals["previous_missed"] else None,
                         newly_missed_as={NAMES[i]:int(newly_as[i]) for i in newly_as.nonzero()[0]})
    return review
