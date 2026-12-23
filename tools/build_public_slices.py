"""Lossless corrections to spatial bins computed from quantized replay coordinates."""
import gzip
import json
from pathlib import Path
import numpy as np
from drive_agent_3d.seg_eval.audit import catalog as cat


def bins(pos):
    z = pos[:, 2]
    dz = float(np.ptp(z))
    height = (np.digitize(z, z.min() + np.array([1, 2]) * dz / 3)
              if dz else np.ones(len(pos), dtype=np.uint8))
    radius = np.linalg.norm(pos[:, :2], axis=1)
    near = radius <= np.median(radius)
    left = pos[:, 1] >= np.median(pos[:, 1])
    return (height + 4 * near + 8 * left).astype('u1')


def build(root, ds):
    if ds not in ('nuscenes', 'semantickitti'):
        raise ValueError('Unsupported scope')
    db = cat.db_open(cat.path_for(ds))
    meta = cat.meta_of(db, ds)
    model = meta['models'][0]
    base = root/ds
    if json.loads((base/'index.json').read_text())['version'] != meta['revision']:
        raise ValueError('Stale archive')
    dest = base/'slices'
    dest.mkdir(exist_ok=True)
    frames = json.loads(gzip.decompress((base/'frames.dap').read_bytes()))
    for off in range(0, len(frames), 64):
        if (dest/f'{off//64}.dap').is_file():
            continue
        delta = bytearray()
        for scene, scan, _, total, _ in frames[off:off+64]:
            _, xyz, g, _, pose, _ = cat.aligned(db, meta, model, scene, scan)
            assert len(g) == total
            rows = db.execute('SELECT cls,ix FROM objects WHERE scene=? AND n=? ORDER BY cls,id', (scene, scan))
            for cls, ix in rows:
                sel = np.cumsum(cat.array(ix, -1))
                assert np.all(g[sel] == cls)
                raw = xyz[sel] @ pose[:3,:3].T + pose[:3,3]
                delta.extend((bins(raw) ^ bins(np.rint(raw * 100))).tobytes())
        (dest/f'{off//64}.dap').write_bytes(gzip.compress(delta, mtime=0))
        if off % 640 == 0:
            print(ds,off,len(frames),flush=True)
    db.close()


if __name__ == '__main__':
    for name in ('nuscenes', 'semantickitti'):
        build(Path(__file__).resolve().parents[1]/'docs/archive', name)
