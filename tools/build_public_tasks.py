"""Export only previously computed nuScenes outputs, excluding sensor images."""
import json,sqlite3, argparse, gzip,struct
from collections import Counter
from pathlib import Path
import numpy as np
from build_public_archive import save,encode
from build_public_boxes import compact
from drive_agent_3d import detection_data as det, trackany_data as track, occupancy_data as occ, forecast_data as future
from drive_agent_3d import bevfusion_data as bev, detection_inference as detectors
from drive_agent_3d.nuscenes_lidarseg import DEFAULT_ROOT
from drive_agent_3d.occupancy_metrics import annotated_cells,voxel_confusion

def voxel(path,payload):
    raw=bytearray()
    metrics=[]
    for grid in payload:
        idx=np.flatnonzero(grid)
        code=idx.astype('<u4')*32+grid.ravel()[idx]
        raw+=struct.pack('<I',len(code))+np.diff(code,prepend=np.uint32(0)).astype('<u4').tobytes()
        metrics.append(np.bincount(grid.ravel(),minlength=3).tolist())
    save(path,raw)
    return metrics

def build(dest,root,full_index=False):
    dest.mkdir(exist_ok=True,parents=True)
    base=det.APP/'.cache'
    index=next((base/'centerpoint').glob('metadata-v2-*.sqlite'))
    db=sqlite3.connect('file:'+str(index)+'?mode=ro',uri=True)
    track.detection_index=lambda r:index
    bev.detection_index=lambda r:index
    bev.camera_index=lambda r:next((base/'fusion').glob('cameras-v*.sqlite'))
    series={};where={}
    for scene,t in db.execute('SELECT scene,token FROM scans WHERE scene IS NOT NULL ORDER BY scene,ts'):
        i=len(series.setdefault(scene,[]));series[scene].append(t);where[t]=[scene,i]
    scenes={s:len(ts) for s,ts in series.items()}
    task=dict(occ={},future=[],tracks={},detections={},scenes=scenes)
    tokens={s["name"]:s["token"] for s in json.loads((root/"v1.0-trainval/scene.json").read_text())}
    for folder in (base/'openoccupancy/predictions').glob('*'):
        if not folder.is_dir():continue
        model='CONet' if 'CONet' in folder.name else 'LiDAR baseline'
        for file in sorted(folder.glob('*.npz')):
            token=file.stem.split('-')[0]
            scene,i=where[token]
            name='occ-'+folder.name+'-'+scene+'-'+str(i)
            grid=occ.prediction_grid(file)
            source=root/'nuScenes-Occupancy'/('scene_'+tokens[scene])/'occupancy'/(token+'.npy')
            xyz,labels=occ.annotation_rows(source)
            hist=voxel_confusion(xyz,labels,grid)
            if np.any(hist < 0): raise ValueError('Invalid OCC histogram')
            gtfile=dest/('native-'+scene+'-'+str(i)+'.dap')
            linear,values=annotated_cells(xyz,labels,grid.shape)
            truth=np.zeros_like(grid)
            truth.ravel()[linear]=np.where(values==255,31,values)
            voxel(gtfile,[truth])
            counts=voxel(dest/(name+'.dap'),[grid])
            task['occ'].setdefault(scene,{}).setdefault(model,{})[i]=dict(name=name,counts=counts[0],hist=hist.tolist())
    for file in sorted((base/'occprophet').glob('*.npz')):
        token=file.stem.split('-')[0]
        scene,i=where[token];name='future-'+str(len(task['future']))
        with np.load(file,allow_pickle=False) as data:
            counts=voxel(dest/(name+'.dap'),[*data['pred'],*data['truth']])
            task['future'].append(dict(scene=scene,anchor=i,name=name,counts=counts,hist=data['hist'].tolist()))
    print('occupancy ready',flush=True)
    for scene in ('scene-0003','scene-0004'):
        frames=track.load_scene(root,scene)
        rows={}
        for file in (base/'trackany3d/predictions').glob('*.json'):
            uid=file.stem.split('-')[0]
            if uid not in frames[0]['boxes']:continue
            predictions=track.read_result(file,len(frames))
            comparison=track.compare_track(frames,uid,predictions)
            poses=[]
            for frame,pr in zip(frames,predictions):
                inv=np.linalg.inv(frame['ego'])
                ctr=inv[:3,:3]@pr['center']+inv[:3,3]
                poses.append(compact(dict(center=ctr,rotation=inv[:3,:3]@pr['rotation'],size=pr['size'],name='car',instance_token=uid)))
            rows[uid]=dict(poses=poses,worst=comparison['worst_frame'],max=comparison['max_error_3d_m'],mean=comparison['mean_error_3d_m'],
                 errors=[f['center_error_3d_m'] for f in comparison['frames']])
        if rows:task['tracks'][scene]=rows
    print('tracks ready',[(s,len(r)) for s,r in task['tracks'].items()],flush=True)
    # A cache key includes every input and weight timestamp. Never guess a cache association.
    for scene in list(series) if full_index else ['scene-0001','scene-0002','scene-0003','scene-0004','scene-0016','scene-0931','scene-1066']:
        for i,t in enumerate(series[scene]):
            scans,sensor,_,_=det.scan_data(db,root,t,10)
            for m in detectors.DETECTORS:
                p=detectors.prediction_path(scans,m)
                if p.is_file():
                    task['detections'].setdefault(scene,{}).setdefault(m,{})[i]=[compact(b) for b in detectors.ego_predictions(p,sensor)]
        print(scene,{m:len(r) for m,r in task['detections'].get(scene,{}).items()},flush=True)
    save(dest/'catalog.dap',task)
    db.close()

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('dest',type=Path)
    args.add_argument('--root',type=Path,default=Path(DEFAULT_ROOT))
    args.add_argument('--full-index',action='store_true')
    p=args.parse_args()
    build(p.dest,p.root,p.full_index)
