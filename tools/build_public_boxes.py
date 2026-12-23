"""Validation LiDAR only. Do not read any cameras, files or device records."""
import argparse
from pathlib import Path
import sqlite3
import numpy as np
from drive_agent_3d import joint_archive as joint, detection_data as det
from drive_agent_3d.seg_eval.audit import catalog
from build_public_archive import save

def compact(box):
    flat=np.r_[box['center'],box['size'],np.asarray(box['rotation']).reshape(-1)]
    return [box['name'],round(box.get('score',1.),5),box.get('instance_token','')]+flat.round(5).tolist()

def bake(index,out):
    frames=catalog.db_open(catalog.path_for('nuscenes'))
    folder=joint.archive_path()
    assert folder is not None
    uri='file:'+str(index)+'?mode=ro'
    nu=sqlite3.connect(uri,uri=True)
    [path]=joint.CACHE.glob('*.sqlite3')
    pred=sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True)
    out.mkdir(exist_ok=True,parents=True)
    rows=list(frames.execute('SELECT token,n,points FROM frames ORDER BY scene,n'))
    for a in range(0,len(rows),32):
        block=[]
        for token,n,count in rows[a:a+32]:
            _,_,pose,sample=det.scan_data(nu,Path('.'),token,1)
            truth=det.ego_annotations(nu,sample,pose)
            forecast=joint.frame_boxes(pred,sample,pose,n,0.)
            block.append([[compact(b) for b in truth],[compact(b) for b in forecast]])
        save(out/(str(a//32)+'.dap'),block)
    frames.close();nu.close();pred.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('index',type=Path)
    p.add_argument('dest',type=Path)
    args=p.parse_args()
    bake(args.index,args.dest)
