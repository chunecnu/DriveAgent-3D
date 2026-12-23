"""Additional public context. Emit only distances and source-backed environmental tags."""
import gzip
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from drive_agent_3d.seg_eval.audit import catalog, report, conditions


def build(folder):
    # The public client resamples scene blocks, never individual frames.
    draws = np.random.default_rng(42).integers(2**32,size=150128,dtype=np.uint32)
    (folder.parent/'app/resample.dap').write_bytes(gzip.compress(draws.astype('<u4').tobytes(),mtime=0))
    for ds in ('semantickitti','nuscenes'):
        db = catalog.db_open(catalog.path_for(ds))
        meta = catalog.meta_of(db,ds)
        model = meta['models'][1 if ds=='semantickitti' else 0]
        spec = report.spec_for(ds,model,meta)
        env = conditions.Environment(spec)
        # Never include free text, geometry, camera names or private annotations.
        tags = {k:sorted(v) for k,v in env.scenes.items() if env.sources[k]=={'description'}}
        base = folder/ds
        objects = json.loads(gzip.decompress((base/'objects.dap').read_bytes()))
        frames = json.loads(gzip.decompress((base/'frames.dap').read_bytes()))
        if meta['revision']!=json.loads((base/'index.json').read_text())['version']:
            raise ValueError('Rebuild the evaluation archive before updating its context')
        distances = []
        if ds=='semantickitti':
            byframe = defaultdict(list)
            for r in objects['rows']:
                byframe[r[0]].append((r[1],int(objects['uids'][r[2]]),r[6]))
            for j,(s,n,_,raw,_) in enumerate(frames):
                f,xyz,gt,p,_,_ = catalog.aligned(db,meta,model,s,n)
                _,_,ids = catalog.read_truth(ds,f)
                assert len(gt)==raw
                sel = (ids>0)&(gt>=0)
                keys = ids[sel].astype('i8')*len(meta['names'])+gt[sel]
                order,ix,numbers = np.unique(keys,return_inverse=True,return_counts=True)
                minima = np.full(len(order),np.inf)
                np.minimum.at(minima,ix,np.linalg.norm(xyz[sel,:2],axis=1))
                lookup = {int(k):(int(num),round(float(v),6)) for k,num,v in zip(order,numbers,minima)}
                for c,uid,size in byframe[j]:
                    num,d = lookup[uid*len(meta['names'])+c]
                    assert num==size
                    distances.append(d)
                if j%500==0:print(ds,j,flush=True)
            assert len(distances)==len(objects['rows'])
        buf = json.dumps(dict(version=meta['revision'],description=tags,nearest=distances),separators=(',',':')).encode()
        (base/'context.dap').write_bytes(gzip.compress(buf,mtime=0))
        print(ds,len(distances),{k:len(v) for k,v in tags.items()},flush=True)
        db.close()


if __name__=='__main__':
    build(Path(__file__).resolve().parents[1]/'docs/archive')
