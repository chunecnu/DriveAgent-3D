"""Bake public LiDAR assets from the same hash-verified scans used by the desktop.
Each pack covers 8 frames in catalog order. Columns: count, xyz (cm, delta),
instance ordinal (sorted by class then ID), GT and one prediction per model.
The evaluation code never reads sampled geometry to compute a metric.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import gzip
import os
import struct
import time

import numpy as np
from drive_agent_3d.seg_eval import sources
from drive_agent_3d.seg_eval.audit import catalog as cat

DATASETS = ('nuscenes', 'semantickitti')
STRIDE = 8

def pack(xyz, ordinal, labels, selection):
    coords = np.rint(xyz[selection] * 100)
    if not np.isfinite(coords).all() or np.abs(coords).max() > 32767:
        raise ValueError('Invalid coordinate')
    result = bytearray(struct.pack('<I', len(coords)))
    for axis in coords.astype('<i2').T:
        result.extend(np.diff(axis, prepend=np.int16(0)).astype('<i2').tobytes())
    result.extend(ordinal[selection].tobytes())
    for label in labels:
        result.extend(label[selection].astype('i1', copy=False).tobytes())
    return result

def publish(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.partial')
    tmp.write_bytes(gzip.compress(bytes(raw), compresslevel=2, mtime=0))
    os.replace(tmp, path)

def bake(ds, args):
    if ds not in DATASETS:
        raise ValueError('Not public')
    db = cat.db_open(cat.path_for(ds))
    meta = cat.meta_of(db, ds)
    models = meta['models']
    frames = list(db.execute('SELECT scene,n FROM frames ORDER BY scene,n'))
    masks = defaultdict(list)
    for s,n,c,uid,ix in db.execute('SELECT scene,n,cls,id,ix FROM objects ORDER BY scene,n,cls,id'):
        masks[s,n].append((c,ix))
    hashes = {(s,n,m): h for s,n,m,h in db.execute('SELECT scene,n,model,pred_hash FROM metrics WHERE status="ok"')}
    if len(hashes) != len(frames) * len(models):
        raise ValueError('Missing prediction')
    start = time.monotonic()
    for i in range(args.start, min(len(frames), args.stop), STRIDE):
        paths = {res: args.dest / res / ds / (str(i // STRIDE) + '.dap') for res in args.quality}
        if not args.force and all(p.is_file() for p in paths.values()):
            continue
        result = {key:bytearray() for key in paths}
        for s,n in frames[i:i+STRIDE]:
            f,xyz,gt,p,ego,_ = cat.aligned(db,meta,models[0],s,n)
            labels = [gt,p]
            for model in models[1:]:
                pred = cat.prediction(ds, f, model, xyz)
                if cat.hash_arrays(pred) != hashes[s,n,model]:
                    raise ValueError('Stale model archive')
                labels.append(pred)
            pos = xyz @ ego[:3,:3].T + ego[:3,3]
            ids = np.zeros(len(gt),dtype='<u2')
            for j,(c,ix) in enumerate(masks[s,n],1):
                indices = np.cumsum(cat.array(ix,-1))
                if (gt[indices]!=c).any() or ids[indices].any():
                    raise ValueError('Instance mask mismatch')
                ids[indices]=j
            if 'full' in paths:
                result['full'] += pack(pos, ids, labels, slice(None))
            if 'lite' in paths:
                # Keep all instance points. Uniform stratified sample for background.
                rng = np.random.default_rng(n+123)
                take = (ids>0)
                stride = max(1,len(gt)//args.context)
                picks = np.arange(0,len(gt)-stride,stride)
                take[picks+rng.integers(stride,size=len(picks))]=True
                result['lite'] += pack(pos, ids, labels, np.flatnonzero(take))
        for key,path in paths.items():
            publish(path,result[key])
        if (i-args.start) % 400==0 or i+STRIDE>=len(frames):
            print(ds,i,len(frames),round(time.monotonic()-start,1),[p.stat().st_size for p in paths.values()],flush=True)
    db.close()

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--dataset',choices=DATASETS,required=True)
    p.add_argument('--context',type=int,default=2600)
    p.add_argument('--quality',choices=('full','lite'),nargs='+',default=['lite','full'])
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stop',type=int,default=100000)
    p.add_argument('--force',action='store_true')
    p.add_argument('--nu-index',type=Path)
    args=p.parse_args()
    if args.start % STRIDE: p.error('start must be a whole block')
    if args.nu_index:
        sources.nu_index=lambda r: args.nu_index
    bake(args.dataset,args)
