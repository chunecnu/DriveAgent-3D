"""Read back every full and preview point. Checks every GT/prediction histogram and instance index."""
from pathlib import Path
import json,gzip,struct,sys
import numpy as np
from collections import defaultdict
root=Path(__file__).resolve().parents[1]/'docs'
def data(p):return gzip.decompress(p.read_bytes())
def test(ds,full):
    folder=root/'archive'/ds
    meta=json.loads((folder/'index.json').read_bytes())
    frame=json.loads(data(folder/'frames.dap'))
    objects=json.loads(data(folder/'objects.dap'))['rows']
    groups=defaultdict(list)
    for r in objects:groups[r[0]].append(r)
    k=len(meta['names'])
    m=len(meta['models'])
    mats=np.zeros((len(frame),m,k*k),dtype='<u4')
    for j in range(m):
        hist=np.frombuffer(data(folder/f'stats{j}.dap'),dtype='<u4')
        off=0
        for i in range(len(frame)):
            num=int(hist[off]);off+=1
            block=hist[off:off+num];ix=block%8192
            valid=ix<k*k*7
            np.add.at(mats[i,j],ix[valid]%(k*k),block[valid]>>13)
            off+=num
        assert off==len(hist)
    def parse(src,off):
        n=struct.unpack_from('<I',src,off)[0]
        ids=np.frombuffer(src,dtype='<u2',offset=off+4+n*6,count=n)
        labels=np.frombuffer(src,dtype='i1',offset=off+4+n*8,count=n*(m+1)).reshape(m+1,n)
        return ids,labels,off+4+n*(9+m)
    for i,f in enumerate(frame):
        if i%8==0:
            block=str(i//8)+'.dap'
            raw=data(full/ds/block);light=data(root/'lite'/ds/block)
            a=b=0
        ids,h,a=parse(raw,a)
        lite,l,b=parse(light,b)
        assert len(ids)==f[3] and len(lite)<=len(ids)
        assert np.array_equal(ids[ids>0],lite[lite>0])
        keep=h[0]>=0
        gt=h[0,keep].astype('i4')*k
        assert ids.max()<=len(groups[i])
        for j in range(m):
            result=np.bincount(gt+h[j+1,keep],minlength=k*k)
            assert np.array_equal(result,mats[i,j]),(ds,i,j)
            assert np.array_equal(h[j+1,ids>0],l[j+1,lite>0])
            obs=np.bincount(ids.astype('i4')*k+h[j+1].astype('i4')+k,minlength=k*(len(groups[i])+2))
            for r in groups[i]:
                for val in r[7][j]:
                    assert obs[(r[3]+1)*k+val%k]==val//k,(ds,i,j,r[3])
        if i%8==7 or i==len(frame)-1:assert a==len(raw) and b==len(light)
        if i%500==0:print(ds,i,flush=True)
    print('PASS',ds,len(frame),m,len(objects),int(mats[:,0].sum()),flush=True)
if __name__=='__main__':
    for ds in ('nuscenes','semantickitti'):test(ds,Path(sys.argv[1]))
