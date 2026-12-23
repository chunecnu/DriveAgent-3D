"""Keep only the visible real scan on the first paint. The archive still has all frames."""
from pathlib import Path
import gzip
import json
import struct

base = Path(__file__).resolve().parents[1]/'docs/app'
sample = json.loads((base/'hero.json').read_text())[0]
raw = gzip.decompress((base/'hero.dap').read_bytes())
offset = 0
for f in sample['frames']:
    size = 4*f['num']
    if f['n']==20:
        assert f['gt']==13 and f['hits']==0
        sample['frames']=[f]
        header = json.dumps(sample,separators=(',',':')).encode()
        data = struct.pack('<I',len(header))+header+raw[offset:offset+size]
        (base/'cover.dap').write_bytes(gzip.compress(data,compresslevel=9,mtime=0))
        break
    offset += size
else:
    raise ValueError('Missing frame 20')
