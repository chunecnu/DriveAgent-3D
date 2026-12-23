"""Validate all staged public nuScenes blocks before adding scenes to release.json."""
import argparse
import gzip
import json
from pathlib import Path
import struct
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('assets', type=Path, help='parent containing group0 ... group3')
parser.add_argument('--through', type=int, default=850, choices=[215,430,645,850])
args = parser.parse_args()
docs = Path(__file__).resolve().parents[1] / 'docs'
catalog = json.loads(gzip.decompress((docs/'tasks/catalog.dap').read_bytes()))['scenes']
validation = json.loads(gzip.decompress((docs/'archive/nuscenes/frames.dap').read_bytes()))
val = {(r[0],r[1]) for r in validation}
assert len(val) == 6019 and len(catalog) == 850
total = predicted = blocks = points = 0
for i, scene in enumerate(sorted(catalog)[:args.through]):
    assert scene.startswith('scene-') and scene[6:].isdigit()
    folder = args.assets / f'group{i//215}' / scene
    count = catalog[scene]
    wanted = {f'{j//8}.dap' for j in range(0,count,8)}
    assert {f.name for f in folder.iterdir()} == wanted, scene
    previous = 0
    for first in range(0,count,8):
        file = folder/f'{first//8}.dap'
        assert file.stat().st_size < 25*1024*1024
        data = gzip.decompress(file.read_bytes())
        cursor = 0
        for j in range(first, min(count, first+8)):
            length, psize, osize = struct.unpack_from('<III',data,cursor)
            cursor += 12
            h = json.loads(data[cursor:cursor+length])
            cursor += length
            assert set(h)=={'n','t','gt','occ','joint','sensor','boxes'}
            n = h['n']
            assert h['t']>previous and n>0
            previous = h['t']
            assert h['joint']==((scene,j+1) in val), (scene,j+1,h['joint'])
            assert struct.unpack_from('<I',data,cursor)[0]==n
            assert psize==4+n*(9+int(h['joint'])) and osize%4==0
            assert np.isfinite(np.asarray(h['sensor'])).all()
            gt = np.frombuffer(data,'i1',n,cursor+4+n*8)
            assert -1<=gt.min() and gt.max()<16
            assert np.bincount(gt[gt>=0],minlength=16).tolist()==h['gt']
            if h['joint']:
                pred = np.frombuffer(data,'i1',n,cursor+4+n*9)
                assert -1<=pred.min() and pred.max()<16
            cursor += psize
            occ = np.frombuffer(data,'<u4',osize//4,cursor)//17
            assert len(h['occ'])==17 and sum(h['occ'])>=len(occ)
            assert (occ[1:]>occ[:-1]).all()
            cursor += osize
            total += 1
            predicted += h['joint']
            points += n
        assert cursor==len(data), file
        blocks += 1
    if (i+1)%50==0:
        print(i+1, total, predicted, blocks, flush=True)
if args.through==850:
    assert total==34149 and predicted==6019
print('PASS', args.through, 'scenes',total,'frames',predicted,'joint',points,'raw points',blocks,'blocks')
