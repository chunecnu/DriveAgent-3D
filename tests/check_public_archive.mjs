import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {Archive} from '../docs/app/archive.js';
for (const [ds,mi,raw,events,low,sustained] of [
 ['nuscenes',0,9621,2937,12596,179],['semantickitti',1,1418,138,2642,148]
]){
 const path='./docs/archive/'+ds+'/';
 const zip=n=>gunzipSync(readFileSync(path+n+'.dap'));
 const json=n=>JSON.parse(zip(n));
 const meta=JSON.parse(readFileSync(path+'index.json'));
 const a=new Archive(meta,json('frames'),json('objects'),json('cases'+mi),zip('stats'+mi).buffer,mi);
 const ids=a.scope({}),c=a.m.names.indexOf(mi?'person':'pedestrian');
 const rows=a.search(ids,{c}),risk=a.search(ids,{tab:'severity'});
 const values=[rows.reduce((s,e)=>s+e.raw,0),rows.length,risk.length,risk.filter(x=>x.sustained>=.5).length];
 console.log(ds,values);
 if(!mi){
 const common=a.search(ids,{tab:'common',c,minFrames:3});
 console.log('common',common.length,new Set(common.map(e=>a.frames[e.f][0])).size);
 assert.equal(common.length,109);assert.equal(new Set(common.map(e=>a.frames[e.f][0])).size,42);
 }
 assert.deepEqual(values,[raw,events,low,sustained]);
}
