"""Public desktop archive. Fail closed on other datasets and stale receipts."""
import argparse
import gzip
import json
import struct
from collections import defaultdict
from pathlib import Path
import numpy as np
from drive_agent_3d.seg_eval.audit import catalog, conditions, events, impact, motion, report
from drive_agent_3d.seg_eval import sources
from drive_agent_3d.seg_eval.temporal import max_gap

PUBLIC = ('nuscenes','semantickitti')
def encode(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False,default=lambda a:a.item()).encode()
def save(path,data):
    content=data if isinstance(data,bytearray) else encode(data)
    path.write_bytes(gzip.compress(bytes(content),compresslevel=6,mtime=0))
    print(path.name, path.stat().st_size,flush=True)

def rounded(x):
    return round(float(x),6) if x is not None else None

def bake(ds,dest):
    if ds not in PUBLIC: raise ValueError('Restricted dataset')
    _statistics(ds, dest / ds)


def _statistics(ds, out, folder=None):
    """Shared encoder for public exports and private temporary staging."""
    out.mkdir(exist_ok=True,parents=True)
    db=catalog.db_open(catalog.path_for(ds, folder))
    meta=catalog.meta_of(db,ds)
    names,models=meta['names'],meta['models']
    k=len(names)
    frames=[]; lookup={}
    for s,n,t,p in db.execute('SELECT scene,n,stamp,points FROM frames WHERE status="ok" ORDER BY scene,n'):
        lookup[s,n]=len(frames)
        frames.append([s,n,t,p])
    if len(frames)!=db.execute('SELECT COUNT(*) FROM frames').fetchone()[0]:
        raise ValueError('Frames missing')
    default=0 if ds=='nuscenes' or len(models)==1 else 1
    spec=report.spec_for(ds,models[default],meta)
    ctx=conditions.Context(db,spec,names)
    for row in frames:
        pose=ctx.frames[row[0],row[1]]['pose']
        row.append([rounded(x) for x in pose[:3].ravel()] if pose is not None else None)
    save(out/'frames.dap',frames)
    uids={}; objects=[]; seen=defaultdict(int); refs={}; neighbors=defaultdict(list)
    for s,n,c,uid,x,y,size,h in db.execute('SELECT scene,n,cls,id,x,y,size,hist FROM objects ORDER BY scene,n,cls,id'):
        fi=lookup[s,n]
        ui=uids.setdefault(uid,len(uids))
        seen[fi]+=1
        hist=catalog.array(h,-1,k)
        assert len(hist)==len(models) and np.all(hist.sum(1)==size)
        dist=[[int(a*k+b) for b,a in enumerate(row) if a] for row in hist]
        # Sparse, lossless (count * classes + predicted class) codes.
        refs[fi,c,uid]=len(objects)
        objects.append([fi,c,ui,seen[fi],rounded(x),rounded(y),size,dist,None,None,0,'unknown','unknown'])
        neighbors[s,n,c].append((x,y,uid))
    tags={}
    for category in motion.categories(ds):
        c=names.index(category)
        for (s,n),f in ctx.frames.items():
            f['neighbors']=neighbors.get((s,n,c),[])
        for run in events.track_runs(db,meta,models[default],' AND o.cls=?',[c],events.Rules()):
            v=run[0]
            prior=ctx.frames.get((v['scene'],v['n']-1))
            f=ctx.frames[v['scene'],v['n']]
            f['previous_valid']=prior is not None and 0<v['time']-prior['stamp']<=max_gap(ds)
            f['prior_id_absent']=not prior or not any(u==v['uid'] for _,_,u in prior['neighbors'])
            motion.motion(run,ctx,category,motion.edges(category))
            motion.behaviors(run,ctx,category)
            for v in run:
                # Class switches depend on model, never reuse default-model tags.
                mask=sum(1<<tags.setdefault(tag,len(tags)) for tag in sorted(v['tags']-{'confusion'}))
                idx=refs[lookup[v['scene'],v['n']],c,v['uid']]
                objects[idx][8:]=[rounded(v['speed']),rounded(v['closing']),mask,v['state'],v['ego'],
                                 rounded(v['z']),rounded(v['longitudinal']),rounded(v['lateral']),v['quality']]
    assert len(tags)<31
    save(out/'objects.dap',dict(uids=list(uids),tags=list(tags),rows=objects))
    del refs,objects,ctx,neighbors
    summaries=[]
    for mi,m in enumerate(models):
        spec=report.spec_for(ds,m,meta)
        if folder and not report.report_path(spec).exists():
            spec=report.prepare(ds,m)
        with report.report(spec) as r:
            assert r.info['coverage']['ok']==len(frames)
            summary=report.summary(r.matrix,names)
            cases=[]
            for kind,s,c,uid,first,last,focus,tag,err,support,major,priority,score in r.db.execute(
                'SELECT kind,scene,cls,uid,first,last,focus,tags,errors,support,major,priority,score FROM cases ORDER BY scene,cls,uid,first,last'):
                bits=sum(1<<(int(a)-1) for a in tag.split(','))
                cases.append([lookup[s,first],lookup[s,last],lookup[s,focus],c,uids[uid] if kind=='object' else -1,bits,err,support,major,kind,priority,score])
            summary['cases']=len(cases)
            summaries.append(summary)
            save(out/('cases%d.dap'%mi),cases)
            del cases
            totals=np.zeros((k,k),np.int64);metrics=bytearray()
            i=0
            for s,n,h in db.execute('SELECT scene,n,hist FROM metrics WHERE model=? AND status="ok" ORDER BY scene,n',(m,)):
                assert lookup[s,n]==i
                mat=catalog.array(h,16,k,k)
                totals+=mat[:7].sum(0)
                ix=np.flatnonzero(mat)
                metrics+=struct.pack('<I',len(ix))
                metrics+=(mat.ravel()[ix].astype('<u4')*8192+ix.astype('<u4')).tobytes()
                i+=1
            assert i==len(frames) and np.array_equal(totals,r.matrix)
            save(out/('stats%d.dap'%mi),metrics)
            print(ds,mi,summary['miou'],summary['points'],flush=True)
    manifest=dict(dataset=ds,names=names,models=models,default=default,version=meta['revision'],gap=max_gap(ds),
        rules=events.EVENT_ZH,enRules=events.EVENT_EN,groups=catalog.GROUPS,actors=[i for i,name in enumerate(names) if name in impact.ACT],
        traffic=[i for i,name in enumerate(names) if name in motion.categories(ds)],summaries=summaries,
        scenes=list(dict.fromkeys(r[0] for r in frames)),count=len(frames))
    (out/'index.json').write_bytes(encode(manifest))
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--dataset',choices=PUBLIC,required=True)
    p.add_argument('--nu-index',type=Path)
    args=p.parse_args()
    if args.nu_index:sources.nu_index=lambda r:args.nu_index
    bake(args.dataset,args.dest)
