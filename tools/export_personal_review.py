"""Write a local-only Waymo review file, containing counts only. Never publish output.

Each --target is SCENE_PREFIX,CLASS,TRACK,FIRST,LAST,FOCUS (zero based).
Each --window is SCENE_PREFIX,FIRST,LAST. Order is preserved across scenes.
Run from an authorized workstation using python -m tools.export_personal_review.
"""
import argparse
import gzip
import json
import os
from pathlib import Path

from drive_agent_3d.seg_eval.audit import catalog


def export(args):
    path = args.out.expanduser().resolve()
    if path.is_relative_to(Path(__file__).resolve().parents[1]) or path.suffix != '.dapr':
        raise ValueError('Save a new .dapr file outside the project')
    db = catalog.db_open(catalog.path_for('waymo'))
    meta = catalog.meta_of(db, 'waymo')
    model = meta['models'][args.model]
    labels = meta['names']
    k = len(labels)
    scenes = [row[0] for row in db.execute('SELECT DISTINCT scene FROM frames ORDER BY scene')]

    def lookup(prefix):
        matches = [s for s in scenes if s.removeprefix('segment-').startswith(prefix.removeprefix('segment-'))]
        if len(matches) != 1:
            raise ValueError('Scene prefix missing or ambiguous')
        return matches[0]

    def sparse(row):
        return {name: int(v) for name, v in zip(labels, row) if v}

    sets = []
    for target in args.target:
        prefix, label, uid, first, last, focus = target.split(',')
        scene = lookup(prefix)
        c = labels.index(label)
        frames = []
        for n, size, h in db.execute(
            'SELECT n,size,hist FROM objects WHERE scene=? AND cls=? AND id=? AND n BETWEEN ? AND ? ORDER BY n',
            (scene, c, uid, int(first), int(last)),
        ):
            v = catalog.array(h, -1, k)[args.model]
            if int(v.sum()) != size:
                raise ValueError('Invalid histogram')
            frames.append([scene, n, sparse(v)])
        if not any(f[1] == int(focus) for f in frames):
            raise ValueError('No target at focus frame')
        sets.append(dict(category=label, uid=uid, focus=int(focus), frames=frames))
    window = []
    for key in args.window:
        prefix, first, last = key.split(',')
        scene = lookup(prefix)
        for n in range(int(first), int(last) + 1):
            h = db.execute("SELECT hist FROM metrics WHERE scene=? AND n=? AND model=? AND status='ok'",
                           (scene, n, model)).fetchone()
            if not h:
                raise ValueError('Missing valid frame')
            window.append([scene, n, sparse(catalog.array(h[0], 16, k, k)[:7].sum(0).sum(1))])
    if window:
        sets.append(dict(frames=window, focus=window[0][1]))
    if not sets:
        raise ValueError('Select at least one target or window')
    content = json.dumps(dict(format='driveagent-counts-v1', model=model, sets=sets),
                         ensure_ascii=False, separators=(',', ':')).encode()
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as out:
        out.write(gzip.compress(content, mtime=0))
    db.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=int, choices=[0, 1], default=1)
    ap.add_argument('--target', action='append', default=[])
    ap.add_argument('--window', action='append', default=[])
    ap.add_argument('out', type=Path)
    export(ap.parse_args())
