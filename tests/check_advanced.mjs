// node tests/check_advanced.mjs [private.dascan private.damine]
import assert from 'node:assert/strict';
import {readFileSync,openAsBlob} from 'node:fs';
import {load} from '../docs/app/archive.js';
import {scan} from '../docs/app/scan-core.js';
import {openPack} from '../docs/app/scan-pack.js';
import {mining} from '../docs/app/mine-worker.js';
import {importPredictions} from '../docs/app/mine-input.js';
import {approach,exposure} from '../docs/app/response-core.js';
import {checkedResponse} from '../docs/app/scan-agent.js';
import {columns} from '../docs/app/mine-features.js';
import {rank,reveal} from '../docs/app/mine-core.js';
globalThis.fetch=async url=>new Response(readFileSync('docs/'+url.replace(/^\.\.\//,'').split('?')[0]));
const ok=()=>{};
assert.equal(approach(10,0,-3,0,2,3).ttc,2.6667);
assert.equal(approach(10,0,3,0,2,3).ttc,null);
assert.equal(approach(10,0,-3,0,2,2).ttc,null);
assert.equal(approach(1,0,0,0,2,2).ttc,0);
assert.equal(approach(10,3,-4,0,2,3).dca,3);
// Exactly 50% belongs to the low-recall segment. The following three frames
// qualify for driving recovery (independent of the older occlusion score).
const pose=[1,0,0,0,0,1,0,0,0,0,1,0],hits=[0,1,2,2,2];
const tiny={frames:hits.map((_,i)=>['only',i,i/2,2,pose]),continuous:()=>true,
 at:i=>[i,0,1,0,5,1,2,hits[i],0,0,0,0,0,0],hits:r=>r[7]};
const recovered=exposure(tiny,{a:0,b:1,c:0,id:1},new Set(hits.keys()),{width:2,seconds:2}).v;
assert.equal(recovered.start,2);assert.equal(recovered.confirm,4);
const error='连续3帧召回率均不低于50%，就视为稳定恢复。';
assert.match(checkedResponse({recoveryRule:true,case:{response:recovered}},error),/严格大于 50%/);
assert.equal(checkedResponse({case:{recovery:{}}},error),error);
for(const ok of ['恢复延迟至少 0.5 秒。','本段分歧占比至少 50%。第 3 帧确认恢复。','疑似遮挡后恢复的召回率门槛是 ≥ 50%。'])
 assert.equal(checkedResponse({recoveryRule:true},ok),ok);
const bytes=new Uint8Array(4+11*2);bytes[0]=2;bytes[23]=1;
const check=()=>columns(bytes.buffer,0,2);
const clean=structuredClone(check());bytes.fill(255,16,22);assert.deepEqual(clean,check());
bytes[22]=1;assert.notDeepEqual(clean,check());
const meta={dataset:'test',actors:[1],names:['road','car'],gap:.8};
const line={scene:'abc',n:1,t:0,xyz:[[1,1],[1,2],[1,1]],preds:[[0,1],[1,1]],pose:[1,0,0,0,0,1,0,0,0,0,1,0],confidence:[[.8,.3],[.8,.8]]};
const file=(...rows)=>new Blob(rows.map(r=>JSON.stringify(r)+'\n'));
const raw=await importPredictions(file(line,{...line,n:2,t:.5,preds:[[1,1],[1,1]]}),meta,ok);
assert.equal(raw.signals.rows[0][0][1][5],1);
assert.equal(raw.signals.rows[1][0][1][4],1);
assert.equal((await raw.cloud(1)).preds[0][0],1);
const isolated=rank(raw.meta,raw.frames,[1],[1],0,raw.signals,null,{mode:'time'});
assert.equal(isolated.selected.length,0);
await assert.rejects(importPredictions(file(line,line),meta,ok));
await assert.rejects(importPredictions(file({...line,preds:[[1,4]]}),meta,ok));
assert.throws(()=>rank(raw.meta,raw.frames,[1],[1],0,raw.signals,null,{budget:0}));
assert.throws(()=>rank(raw.meta,raw.frames,[1],[1],0,raw.signals,null,{mode:'aux'}));
assert.throws(()=>rank(raw.meta,raw.frames,[1],[1],0,{...raw.signals,version:'other'},null));
assert.equal(reveal(isolated,{k:2,m:meta,frames:raw.frames,frameMat:()=>[3,0,0,0]}).precision,null);
const pack=process.argv[2]&&await openPack(await openAsBlob(process.argv[2]));
for(const ds of ['nuscenes','semantickitti',...(pack?['waymo']:[])]){
 const local=ds==='waymo'?pack:null;
 const m=local?local.m:JSON.parse(readFileSync('docs/archive/'+ds+'/index.json'));
 const a=local?await local.archive(m.default):await load(ds,m.default);
 const run=scan(a,{}),r=run.summary.response;
 assert.equal(r.valid,r.counts.response+r.counts.pending);assert.equal(r.total,run.summary.risk.low);
 for(const e of run.lists.response){
  const v=e.response;
  assert.ok(v.start>v.anchor&&v.confirm===v.start+2&&v.meters>=0);
  const i=e.a+v.start-v.anchor;
  let d=0;
  for(let f=e.a+1;f<=i;f++){
   const p=a.frames[f][4],q=a.frames[f-1][4];d+=Math.hypot(p[3]-q[3],p[7]-q[7]);
  }
  assert.ok(Math.abs(v.meters-d)<.00006);
  for(let j=i;j<i+3;j++){const item=a.at(j,e.c,e.id);assert.ok(a.hits(item)*2>item[6])}
 }
 for(const e of run.lists.pending)assert.equal(e.response.meters,null);
 for(const e of run.lists.closePass)assert.ok(Math.abs(e.response.delta)<=.5&&e.response.offset<=r.opts.width);
 console.log(ds,r.total,r.valid,r.counts,r.median,r.medianDelay,r.p90,run.lists.response[0]?.response);
 const mine=mining(a,run,local);
 const old=a.frameMat;a.frameMat=()=>{throw Error('GT leaked')};
 const picked=await mine({kind:'mine',budget:100,cache:local?await openAsBlob(process.argv[3]):null},ok);
 const blind=await mine({kind:'mineFrame',index:0,n:picked.windows[0].frame});
 assert.ok(!('evaluation' in blind));
 a.frameMat=old;
 const before=JSON.stringify(picked),v=await mine({kind:'validate'},ok);
 for(const [i,w] of picked.windows.entries()){
  for(let n=w.first;n<=w.last;n++){
   const view=await mine({kind:'mineFrame',index:i,n});
   assert.equal(view.evaluation.frame,n);
   assert.equal(view.evaluation.category,w.category);
   const f=w.f+n-w.frame;
   assert.equal(n,a.frames[f][1]);assert.equal(a.frames[f][0],w.scene);
   const mat=a.frameMat(f),k=a.k,c=w.c;
   assert.equal(view.evaluation.gt,Array.from(mat.slice(c*k,c*k+k)).reduce((a,b)=>a+b,0));
   assert.equal(view.evaluation.tp,mat[c*k+c]);
   assert.equal(view.evaluation.pred,Array.from({length:k},(_,j)=>mat[j*k+c]).reduce((a,b)=>a+b,0));
   if(n===w.frame)assert.deepEqual(view.evaluation,v.details[i].peak);
  }
 }
 console.log('verified frames',ds,picked.windows.reduce((s,w)=>s+w.last-w.first+1,0));
 assert.deepEqual(v,await mine({kind:'validate'},ok));
 assert.equal(JSON.stringify(picked),before);
 assert.ok(v.exact<=v.hits&&v.hits<=v.n&&v.n>0);
 assert.equal(picked.windows.length,v.n);
 const {details,...report}=v;
 console.log(ds,picked.blocks,picked.candidates,picked.windows[0].category,report);
 const sample=await mine({kind:'mine',cap:1},ok);
 assert.equal(sample.scenes,sample.windows.length);
 assert.ok(!('evaluation' in await mine({kind:'mineFrame',index:0,n:sample.windows[0].frame})));
 const limited=await mine({kind:'mine',mode:'time',budget:7},ok);assert.ok(limited.windows.length<=7);
 if(process.env.ALL_MODELS==='1')for(const [index,name] of m.models.entries()){
  if(index===m.default)continue;
  const b=local?await local.archive(index):await load(ds,index);
  const alt=scan(b,{});
  const tool=mining(b,alt,local);
  const q=await tool({kind:'mine',budget:100,cache:local?await openAsBlob(process.argv[3]):null},ok);
  assert.equal(q.model,name);assert.equal(q.frames,m.count);
  const metrics=await tool({kind:'validate'},ok);
  assert.ok(metrics.exact<=metrics.hits&&metrics.hits<=metrics.n);
  const flags=alt.summary.response;
  assert.equal(flags.valid,flags.counts.response+flags.counts.pending);
  console.log('variant',name,'selected',metrics.n,'confirmed',flags.counts.response);
 }
 const own=await mine({kind:'mine',file:file(line),mode:'uncertain'},ok);
 assert.equal(own.external,true);
 assert.ok(!('evaluation' in await mine({kind:'mineFrame',index:0,n:own.windows[0].frame})));
 await assert.rejects(mine({kind:'validate'},ok));
}
console.log('PASS • projection, response, blind mining, isolated validation, private files');
