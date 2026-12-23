"""Export a validation snapshot for browser-only analysis. Never publish this file.

Run from the repo root: python -m tools.export_scan_pack waymo ~/waymo.dascan
Optionally add --with-points ~/waymo-with-points.dascan for a seekable copy with
full-resolution evidence. Each compressed frame can be read independently.
"""
import argparse
import gzip
import hashlib
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

from drive_agent_3d.seg_eval.audit import catalog
from tools.build_public_archive import _statistics, encode
from tools.build_public_clouds import pack


def target(path):
    path = path.expanduser().resolve()
    if (path.suffix != '.dascan' or path.is_relative_to(Path(__file__).resolve().parents[1])
            or path.exists()):
        raise ValueError('Choose a new .dascan outside the project')
    return path


def scans(ds, folder):
    db = catalog.db_open(catalog.path_for(ds, folder))
    try:
        meta = catalog.meta_of(db, ds)
        models = meta['models']
        for j, (s, n) in enumerate(db.execute('SELECT scene,n FROM frames ORDER BY scene,n')):
            f, xyz, gt, pred, ego, _ = catalog.aligned(db, meta, models[0], s, n)
            labels = [gt, pred]
            for model in models[1:]:
                p = catalog.prediction(ds, f, model, xyz)
                digest = db.execute('SELECT pred_hash FROM metrics WHERE scene=? AND n=? AND model=?',
                                    (s, n, model)).fetchone()[0]
                if catalog.hash_arrays(p) != digest:
                    raise ValueError('Stale prediction')
                labels.append(p)
            ids = np.zeros(len(gt), dtype='<u2')
            for i, (c, ix) in enumerate(db.execute(
                    'SELECT cls,ix FROM objects WHERE scene=? AND n=? ORDER BY cls,id', (s, n)), 1):
                positions = np.cumsum(catalog.array(ix, -1))
                if (gt[positions] != c).any() or ids[positions].any() or i >= 65536:
                    raise ValueError('Mismatched instance indices')
                ids[positions] = i
            pos = xyz @ ego[:3, :3].T + ego[:3, 3]
            yield str(j), gzip.compress(pack(pos, ids, labels, slice(None)), compresslevel=1, mtime=0)
            if not j % 250:
                print('Point frames', j+1, flush=True)
    finally:
        db.close()


def bundle(path, staging, extra=()):
    entries = {}
    with tempfile.NamedTemporaryFile(dir=path.parent) as file:
        def add(name, data):
            entries[name] = [file.tell(), len(data), hashlib.sha256(data).hexdigest()]
            file.write(data)
        for part in sorted(staging.iterdir()):
            add(part.name, part.read_bytes())
        for name, data in extra:
            add(name, data)
        index = encode(entries)
        file.write(index)
        file.write(struct.pack('<I8s', len(index), b'DASCAN01'))
        file.flush()
        os.link(file.name, path)
    print('Saved', path, path.stat().st_size, flush=True)


def export(ds, path, full=None, folder=None):
    path = target(path)
    if full:
        full = target(full)
        if full == path:
            raise ValueError('Use two paths')
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp)
        _statistics(ds, staging, folder)
        bundle(path, staging)
        if full:
            bundle(full, staging, scans(ds, folder))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dataset', choices=catalog.DISPLAY)
    ap.add_argument('out', type=Path)
    ap.add_argument('--with-points', type=Path)
    ap.add_argument('--folder', help='Optional previously indexed segmentation_imports slug')
    args = ap.parse_args()
    if args.folder:
        catalog.manifest(args.dataset, args.folder)
    export(args.dataset, args.out, args.with_points, args.folder)
