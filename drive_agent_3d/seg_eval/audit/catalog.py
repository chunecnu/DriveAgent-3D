"""Immutable single-model point accounting. The CLI alone registers local archives."""

from contextlib import closing, contextmanager
from pathlib import Path
import hashlib
import json
import sqlite3
import zlib
import numpy as np

from ..sources import TAXONOMY, MODELS, prediction_path, read_truth, wm
from ..study import require_access
from ..evidence import locate

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / ".cache/seg_audits"
INBOX = ROOT / "assets/segmentation_imports"
VERSION = 1
THINGS = {
    "nuscenes": set(TAXONOMY["nuscenes"][:10]),
    "semantickitti": set(TAXONOMY["semantickitti"][:8]),
    "waymo": wm.THINGS,
}
GROUPS = (
    "0-10",
    "10-20",
    "20-30",
    "30-40",
    "40-50",
    "50-70",
    "70+",
    "front",
    "left",
    "rear",
    "right",
    "z<-1",
    "-1<=z<0",
    "0<=z<2",
    "z>=2",
    "edge FN",
)
DISPLAY = {"semantickitti": "SemanticKITTI", "nuscenes": "nuScenes", "waymo": "Waymo"}


def hash_arrays(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        if a is not None:
            h.update(np.ascontiguousarray(a))
    return h.hexdigest()


def order_digest(xyz):
    return hash_arrays(np.asarray(xyz, dtype="<f4"))


def frame_digest(xyz, gt, extra):
    return hash_arrays(np.asarray(xyz, dtype="<f4"), np.asarray(gt, dtype="i1"), extra)


def validate(xyz, gt, k):
    if (
        gt.ndim != 1
        or not len(gt)
        or xyz.shape != (len(gt), 3)
        or not np.isfinite(xyz).all()
        or abs(xyz).max() > 1e6
    ):
        raise ValueError("invalid_xyz")
    if gt.dtype.kind not in "iu" or gt.min() < -1 or gt.max() >= k or gt.max() < 0:
        raise ValueError("invalid_truth")


def checked_prediction(p, size, k, mapping=None):
    if p.shape != (size,) or p.dtype.kind not in "iu":
        raise ValueError("point_count_or_type")
    if mapping:
        values, inverse = np.unique(p, return_inverse=True)
        if any(str(v) not in mapping for v in values):
            raise ValueError("unmapped_label")
        p = np.asarray([mapping[str(v)] for v in values])[inverse]
    if p.min() < 0 or p.max() >= k:
        raise ValueError("invalid_prediction")
    return np.ascontiguousarray(p, dtype="i1")


def manifest(dataset, folder):
    if not folder or not folder.isascii() or not folder.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Use an archive slug, not a path.")
    root = (INBOX / folder).resolve()
    if root.parent != INBOX.resolve():
        raise ValueError("Invalid archive root.")
    m = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    name = m["model"]
    if (
        m["dataset"] != dataset
        or not isinstance(name, str)
        or not name.strip()
        or len(name) > 80
        or name in MODELS[dataset]
        or not all(c.isalnum() or c in "._- ·" for c in name)
    ):
        raise ValueError("Invalid dataset or model name.")
    if not isinstance(m.get("order"), dict):
        raise ValueError("Supply SHA256 point-order digests.")
    mapping = {str(int(i)): TAXONOMY[dataset].index(c) for i, c in m.get("labels", {}).items()}
    return dict(folder=folder, model=name, mapping=mapping, order=m["order"])


def prediction(ds, frame, model, xyz, custom=None):
    mapping = None
    if custom:
        rel = f"{frame.scene}/{frame.token}"
        if custom["order"].get(rel) != order_digest(xyz):
            raise ValueError("point_order_mismatch")
        base = (INBOX / custom["folder"]).resolve()
        p = (base / (rel + ".npy")).resolve()
        if base.parent != INBOX.resolve() or not p.is_relative_to(base):
            raise ValueError("archive_path_invalid")
        mapping = custom["mapping"]
    else:
        p = prediction_path(ds, frame, model)
    return checked_prediction(np.load(p, allow_pickle=False), len(xyz), len(TAXONOMY[ds]), mapping)


def blob(a):
    return zlib.compress(np.ascontiguousarray(a, dtype="<i4").tobytes(), 1)


def array(buf, *shape):
    return np.frombuffer(zlib.decompress(buf), dtype="<i4").reshape(shape)


def grid_indices(xyz, origin):
    return np.floor((xyz @ origin[:2, :3].T + origin[:2, 3]) / 2.0).astype(np.int32)


def fp_cells(pos, gt, pred, things):
    fp = (gt >= 0) & ~things[gt] & things[pred]
    sel = np.flatnonzero(fp)
    if len(sel) == 0:
        return np.empty((0, 4), np.int32)
    x, y = pos[sel].T
    # Unique per class and 2x2 m world cell. Count observations, never infer object IDs.
    x0, y0 = int(x.min()), int(y.min())
    w, h = int(x.max()) - x0 + 1, int(y.max()) - y0 + 1
    v, c = np.unique((pred[sel].astype("i8") * w + (x - x0)) * h + (y - y0), return_counts=True)
    return np.column_stack((v // h // w, v // h % w + x0, v % h + y0, c))


def path_for(ds, folder=None):
    if ds not in TAXONOMY:
        raise ValueError("Unknown dataset")
    return CACHE / (ds + ("-" + folder if folder else "") + ".sqlite")


def db_open(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    return db


def meta_of(db, ds):
    meta = json.loads(db.execute("SELECT data FROM meta").fetchone()[0])
    if (
        meta["dataset"] != ds
        or meta["version"] != VERSION
        or tuple(meta["names"]) != tuple(TAXONOMY[ds])
    ):
        raise ValueError("Incompatible validation index.")
    return meta


def registry(ds):
    require_access(ds)
    out = {}
    for p in sorted(CACHE.glob(ds + "*.sqlite")):
        if p.stem != ds and not p.stem.startswith(ds + "-"):
            continue
        with closing(db_open(p)) as db:
            for m in meta_of(db, ds)["models"]:
                if m in out:
                    raise ValueError("Duplicate archive identity.")
                out[m] = p
    return out


@contextmanager
def opened(ds, model, revision=None):
    sources = registry(ds)
    if model not in sources:
        raise ValueError("No validation index for this model.")
    with closing(db_open(sources[model])) as db:
        meta = meta_of(db, ds)
        if revision and revision != meta["revision"]:
            raise ValueError("Archive updated. Rerun analysis.")
        yield db, meta


def aligned(db, meta, model, scene, n):
    ds = meta["dataset"]
    require_access(ds)
    r = db.execute(
        """SELECT f.*,m.pred_hash,m.status AS ready FROM frames f JOIN metrics m USING(scene,n)
        WHERE f.scene=? AND f.n=? AND m.model=?""",
        (scene, n, model),
    ).fetchone()
    if not r or r["ready"] != "ok":
        raise ValueError("Scan unavailable in this snapshot.")
    f = locate(ds, scene, n, r["stamp"], r["token"])
    xyz, t, extra = read_truth(ds, f)
    if frame_digest(xyz, t, extra) != r["signature"]:
        raise ValueError("Point order, GT or pose changed. Re-index.")
    spec = manifest(ds, meta["folder"]) if meta.get("folder") else None
    p = prediction(ds, f, model, xyz, spec)
    if hash_arrays(p) != r["pred_hash"]:
        raise ValueError("Predictions changed. Re-index.")
    ego, world = [np.frombuffer(r[k], "<f8").reshape(4, 4) for k in ("ego", "world")]
    return f, xyz, t, p, ego, world


def indices(db, scene, n, k, uid):
    r = db.execute(
        "SELECT ix FROM objects WHERE scene=? AND n=? AND cls=? AND id=?", (scene, n, k, str(uid))
    ).fetchone()
    return np.cumsum(array(r[0], -1)) if r else np.empty(0, dtype=np.int64)
