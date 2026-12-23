import assert from 'node:assert/strict';
import {openAsBlob,readFileSync} from 'node:fs';
import {load} from '../docs/app/archive.js';
import {openPack} from '../docs/app/scan-pack.js';
import {scan} from '../docs/app/scan-core.js';
import {reverse} from '../docs/app/reverse.js';
globalThis.fetch=async url=>new Response(readFileSync('docs/'+url.split('?')[0]));
for(const ds of ['nuscenes','semantickitti','waymo']){
 if(ds==='waymo'&&!process.argv[2])continue;
 const pack=ds==='waymo'?await openPack(await openAsBlob(process.argv[2])):null;
 const n=pack?1:(await load(ds)).m.models.length;
 for(let mi=0;mi<n;mi++){
  const a=pack?await pack.archive(pack.m.default):await load(ds,mi);
  const run=scan(a,{}),{segments,out}=await reverse(a,run,pack,(_,p)=>{if(Math.round(p)%20===0)console.log('progress',p)});
  const sum=f=>segments.reduce((v,e)=>v+f(e),0);
  assert.equal(sum(e=>e.err)+out.missingPose,out.points);
  assert.equal(sum(e=>e.ghost.inside),out.inside);
  assert.equal(sum(e=>e.ghost.eligible),out.eligible);
  assert.ok(segments.every(e=>e.ghost.peak>0&&a.frames[e.a][0]===a.frames[e.b][0]));
  console.log(ds,a.mi,out);
 }
}
