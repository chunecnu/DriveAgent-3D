"""Export nuScenes annotated keyframes only. Never publish image files or internal paths."""
import argparse, json, time, sqlite3, gzip, struct
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from drive_agent_3d import nuscenes_classes as labels, detection_data as detection, joint_archive as joint
from drive_agent_3d import occupancy_data as occ
from build_public_clouds import pack
from build_public_boxes import compact
from build_public_archive import encode

def occupancy(path):
    # Native count per label, downsample only the visualization to 0.8m.
    xyz,label=occ.occupied_cells(path,True)
    counts=np.bincount(label,minlength=17).tolist()
    cell=xyz[:,0].astype('i4')//4*1280 + xyz[:,1].astype('i4')//4*10 + xyz[:,2].astype('i4')//4
    key,amount=np.unique(cell*17+label,return_counts=True)
    ix,cls=np.divmod(key,17)
    order=np.lexsort((cls,-amount,ix))
    chosen=order[np.r_[True,np.diff(ix[order])!=0]] if len(order) else order
    return counts,key[chosen].astype('<u4').tobytes()

def build(args):
    root,output=args.root,args.output
    tables=root/'v1.0-trainval'
    scenes={r['name']:r['token'] for r in json.loads((tables/'scene.json').read_text())}
    mapping={r['sample_data_token']:r['filename'] for r in json.loads((tables/'lidarseg.json').read_text())}
    conn=sqlite3.connect('file:'+str(args.index)+'?mode=ro',uri=True)
    names=sorted(scenes)
    rows=defaultdict(list)
    for scene,token,file,t in conn.execute('SELECT scene,token,file,ts FROM scans WHERE scene IS NOT NULL ORDER BY scene,ts'):
        if token not in mapping or not file.startswith('samples/LIDAR_TOP/'): raise ValueError('unauthorized sensor')
        rows[scene].append((token,file,t))
    assert len(rows)==len(names) and len(mapping)==sum(map(len,rows.values()))
    output.mkdir(exist_ok=True,parents=True)
    folder=joint.archive_path()
    def export(scene):
        directory=output/scene
        directory.mkdir(exist_ok=True,parents=True)
        db=sqlite3.connect('file:'+str(args.index)+'?mode=ro',uri=True)
        for i0 in range(0,len(rows[scene]),8):
            path=directory/(str(i0//8)+'.dap')
            if path.exists():continue
            data=bytearray()
            for token,file,ts in rows[scene][i0:i0+8]:
                _,sensor,pose,sample=detection.scan_data(db,root,token,1)
                truth=detection.ego_annotations(db,sample,pose)
                gt=labels.RAW_TO_TRAIN[np.fromfile(root/mapping[token],dtype='u1')]
                xyz=np.fromfile(root/file,dtype='<f4').reshape(-1,5)[:,:3]
                if len(xyz)!=len(gt):raise ValueError('GT length')
                pts=xyz@sensor[:3,:3].T+sensor[:3,3]
                joint_file=folder/'lidarseg/val'/(token+'_lidarseg.bin')
                pred=joint.read_labels(folder,token,len(gt)) if joint_file.is_file() else None
                labels_frame=[gt] if pred is None else [gt,pred]
                raw=pack(pts,np.zeros(len(gt),'<u2'),labels_frame,slice(None))
                counts,cells=occupancy(root/'nuScenes-Occupancy'/('scene_'+scenes[scene])/'occupancy'/(token+'.npy'))
                h=encode(dict(n=len(gt),t=ts,gt=np.bincount(gt[gt>=0],minlength=16).tolist(),occ=counts,
                   joint=pred is not None,sensor=sensor.round(7).tolist(),boxes=[compact(b) for b in truth]))
                data+=struct.pack('<III',len(h),len(raw),len(cells))+h+raw+cells
            temp=path.with_suffix('.tmp')
            temp.write_bytes(gzip.compress(bytes(data),compresslevel=1,mtime=0))
            temp.replace(path)
        db.close()
        return scene
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for j,s in enumerate(ex.map(export,names[args.start:args.limit])):
            if j%10==0 or j==len(names)-1:print(j,s,round(time.monotonic()-start,1),flush=True)
    args.summary.write_bytes(encode({s:len(rows[s]) for s in names[args.start:args.limit]}))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','index','output','summary'):p.add_argument(name,type=Path)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--limit',type=int,default=850)
    p.add_argument('--jobs',type=int,default=3)
    build(p.parse_args())
